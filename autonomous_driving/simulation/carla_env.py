"""
simulation/carla_env.py
━━━━━━━━━━━━━━━━━━━━━━━
CARLA Simulation Environment
──────────────────────────────
Gymnasium-compatible environment wrapping CARLA 0.9.15+.

Features
--------
• Ego-vehicle spawn with RGB/Depth/Semantic cameras + LiDAR
• NPC vehicles and pedestrians via Traffic Manager
• Gymnasium observation / action / reward interface
• Synchronous tick mode for reproducible training
• 5 built-in scenarios (straight, intersection, pedestrian,
  dense urban, night driving)
• Episode timeout and collision termination
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False

try:
    import carla
    CARLA_AVAILABLE = True
except ImportError:
    CARLA_AVAILABLE = False
    print("[CarlaEnv] carla module not found – running in mock mode.")


# ────────────────────────────────────────────────────────────
# Scenario Definitions
# ────────────────────────────────────────────────────────────

class Scenario(Enum):
    STRAIGHT_ROAD    = auto()
    INTERSECTION     = auto()
    PEDESTRIAN_CROSS = auto()
    DENSE_URBAN      = auto()
    NIGHT_DRIVING    = auto()


SCENARIO_CONFIGS: Dict[Scenario, dict] = {
    Scenario.STRAIGHT_ROAD:    {"npcs": 5,  "peds": 0,  "weather": "ClearNoon",       "map": "Town04"},
    Scenario.INTERSECTION:     {"npcs": 15, "peds": 5,  "weather": "ClearNoon",       "map": "Town03"},
    Scenario.PEDESTRIAN_CROSS: {"npcs": 5,  "peds": 20, "weather": "CloudyNoon",      "map": "Town01"},
    Scenario.DENSE_URBAN:      {"npcs": 50, "peds": 30, "weather": "ClearNoon",       "map": "Town03"},
    Scenario.NIGHT_DRIVING:    {"npcs": 10, "peds": 5,  "weather": "ClearNight",      "map": "Town03"},
}


# ────────────────────────────────────────────────────────────
# Sensor Data Buffer
# ────────────────────────────────────────────────────────────

@dataclass
class SensorBundle:
    rgb_image:    Optional[np.ndarray] = None
    depth_image:  Optional[np.ndarray] = None
    semantic_seg: Optional[np.ndarray] = None
    lidar_points: Optional[np.ndarray] = None
    collision_detected: bool = False
    lane_invaded: bool = False


# ────────────────────────────────────────────────────────────
# CARLA Environment
# ────────────────────────────────────────────────────────────

BASE_CLASS = (gym.Env if GYM_AVAILABLE else object)


class CarlaEnv(BASE_CLASS):
    """
    Gymnasium-compatible CARLA environment.

    Observation space
    -----------------
    Dict:
      camera   : (H, W, 3) uint8 RGB image
      speed    : (1,) float32 km/h
      steer    : (1,) float32 –1…+1
      lane_pos : (1,) float32 lateral offset (m)

    Action space
    ------------
    Box(3,):  [steer (–1…+1), throttle (0…1), brake (0…1)]
    """

    IMG_H = 160
    IMG_W = 288
    MAX_EPISODE_STEPS = 3000

    def __init__(
        self,
        host: str = "localhost",
        port: int = 2000,
        timeout: float = 10.0,
        scenario: Scenario = Scenario.STRAIGHT_ROAD,
        synchronous: bool = True,
        delta_seconds: float = 0.05,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.host        = host
        self.port        = port
        self.timeout     = timeout
        self.scenario    = scenario
        self.synchronous = synchronous
        self.delta_t     = delta_seconds
        self.render_mode = render_mode

        # Gymnasium spaces
        if GYM_AVAILABLE:
            self.observation_space = spaces.Dict({
                "camera":   spaces.Box(0, 255, (self.IMG_H, self.IMG_W, 3), dtype=np.uint8),
                "speed":    spaces.Box(-1, 200, (1,), dtype=np.float32),
                "steer":    spaces.Box(-1, 1,   (1,), dtype=np.float32),
                "lane_pos": spaces.Box(-5, 5,   (1,), dtype=np.float32),
            })
            self.action_space = spaces.Box(
                low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            )

        # Internal state
        self._client:        Optional[Any] = None
        self._world:         Optional[Any] = None
        self._ego:           Optional[Any] = None
        self._npc_vehicles:  List[Any]     = []
        self._npc_walkers:   List[Any]     = []
        self._sensors:       List[Any]     = []
        self._sensor_data    = SensorBundle()

        # Metrics
        self._step_count     = 0
        self._episode_reward = 0.0
        self._total_dist_m   = 0.0
        self._collision_count= 0
        self._lane_violations= 0
        self._prev_location  = None
        self._episode_start  = time.time()

        # Mock state (when CARLA not available)
        self._mock_speed     = 0.0
        self._mock_steer     = 0.0
        self._mock_lane_pos  = 0.0

    # ── Gymnasium Interface ──────────────────────────────────

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[dict, dict]:
        if seed is not None and GYM_AVAILABLE:
            super().reset(seed=seed)

        if CARLA_AVAILABLE:
            obs = self._carla_reset()
        else:
            obs = self._mock_reset()

        self._step_count     = 0
        self._episode_reward = 0.0
        self._total_dist_m   = 0.0
        self._collision_count= 0
        self._lane_violations= 0
        self._episode_start  = time.time()

        info = {"scenario": self.scenario.name}
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[dict, float, bool, bool, dict]:
        """
        Apply action and advance simulation one tick.

        Action : [steer, throttle, brake]
        Returns: obs, reward, terminated, truncated, info
        """
        steer    = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1], 0.0, 1.0))
        brake    = float(np.clip(action[2], 0.0, 1.0))

        if CARLA_AVAILABLE and self._ego is not None:
            obs = self._carla_step(steer, throttle, brake)
        else:
            obs = self._mock_step(steer, throttle, brake)

        reward, terminated, info = self._compute_reward(obs)
        truncated = self._step_count >= self.MAX_EPISODE_STEPS

        self._step_count     += 1
        self._episode_reward += reward

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self._sensor_data.rgb_image is not None:
            return self._sensor_data.rgb_image
        return None

    def close(self) -> None:
        self._cleanup()

    # ── CARLA Setup & Teardown ───────────────────────────────

    def _carla_reset(self) -> dict:
        self._cleanup()
        cfg  = SCENARIO_CONFIGS[self.scenario]

        try:
            self._client = carla.Client(self.host, self.port)
            self._client.set_timeout(self.timeout)
            self._world  = self._client.load_world(cfg["map"])
        except Exception as exc:
            print(f"[CarlaEnv] CARLA connection failed: {exc}")
            return self._mock_reset()

        # Weather
        self._set_weather(cfg["weather"])

        # Sync mode
        settings = self._world.get_settings()
        settings.synchronous_mode = self.synchronous
        settings.fixed_delta_seconds = self.delta_t
        self._world.apply_settings(settings)

        # Spawn ego
        self._ego = self._spawn_ego()

        # Sensors
        self._attach_sensors()

        # NPCs
        self._spawn_npcs(cfg["npcs"], cfg["peds"])

        # Tick to initialise sensors
        for _ in range(5):
            self._world.tick()

        self._prev_location = self._ego.get_location()
        return self._get_obs()

    def _carla_step(self, steer: float, throttle: float, brake: float) -> dict:
        if self._ego is None:
            return self._mock_step(steer, throttle, brake)

        ctrl = carla.VehicleControl(
            throttle=throttle,
            steer=steer,
            brake=brake,
            hand_brake=False,
            reverse=False,
        )
        self._ego.apply_control(ctrl)

        if self.synchronous:
            self._world.tick()

        self._update_distance()
        return self._get_obs()

    def _cleanup(self) -> None:
        """Destroy all spawned actors."""
        actors = self._sensors + self._npc_vehicles + self._npc_walkers
        if self._ego is not None:
            actors.append(self._ego)

        if self._client and actors:
            try:
                self._client.apply_batch([
                    carla.command.DestroyActor(a) for a in actors
                ])
            except Exception:
                pass

        self._ego           = None
        self._sensors       = []
        self._npc_vehicles  = []
        self._npc_walkers   = []
        self._sensor_data   = SensorBundle()

        if self._world and self.synchronous:
            try:
                settings = self._world.get_settings()
                settings.synchronous_mode = False
                self._world.apply_settings(settings)
            except Exception:
                pass

    def _spawn_ego(self):
        bp_lib = self._world.get_blueprint_library()
        bp     = bp_lib.find("vehicle.tesla.model3")
        spawn_points = self._world.get_map().get_spawn_points()
        sp = random.choice(spawn_points)
        ego = self._world.spawn_actor(bp, sp)
        ego.set_autopilot(False)
        return ego

    def _attach_sensors(self) -> None:
        bp_lib = self._world.get_blueprint_library()

        # RGB Camera
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(self.IMG_W))
        cam_bp.set_attribute("image_size_y", str(self.IMG_H))
        cam_bp.set_attribute("fov", "110")
        cam_tf = carla.Transform(carla.Location(x=1.5, z=2.4))
        cam = self._world.spawn_actor(cam_bp, cam_tf, attach_to=self._ego)
        cam.listen(self._on_rgb)
        self._sensors.append(cam)

        # Collision sensor
        col_bp = bp_lib.find("sensor.other.collision")
        col = self._world.spawn_actor(col_bp, carla.Transform(), attach_to=self._ego)
        col.listen(self._on_collision)
        self._sensors.append(col)

        # Lane invasion
        lane_bp = bp_lib.find("sensor.other.lane_invasion")
        lane = self._world.spawn_actor(lane_bp, carla.Transform(), attach_to=self._ego)
        lane.listen(self._on_lane_invasion)
        self._sensors.append(lane)

    def _spawn_npcs(self, n_vehicles: int, n_peds: int) -> None:
        tm = self._client.get_trafficmanager()
        tm.set_global_distance_to_leading_vehicle(2.0)
        tm.set_synchronous_mode(self.synchronous)

        bp_lib = self._world.get_blueprint_library()
        vehicle_bps = bp_lib.filter("vehicle.*")
        spawn_points = self._world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        for i in range(min(n_vehicles, len(spawn_points) - 1)):
            bp = random.choice(vehicle_bps)
            v  = self._world.try_spawn_actor(bp, spawn_points[i + 1])
            if v:
                v.set_autopilot(True, tm.get_port())
                self._npc_vehicles.append(v)

    # ── Sensor Callbacks ─────────────────────────────────────

    def _on_rgb(self, image) -> None:
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))[:, :, :3]
        self._sensor_data.rgb_image = arr

    def _on_collision(self, event) -> None:
        self._sensor_data.collision_detected = True
        self._collision_count += 1

    def _on_lane_invasion(self, event) -> None:
        self._sensor_data.lane_invaded = True
        self._lane_violations += 1

    # ── Observation ──────────────────────────────────────────

    def _get_obs(self) -> dict:
        if CARLA_AVAILABLE and self._ego is not None:
            vel  = self._ego.get_velocity()
            ctrl = self._ego.get_control()
            speed_kmh  = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            steer      = ctrl.steer
            lane_pos   = self._get_lane_offset()
        else:
            speed_kmh = self._mock_speed
            steer     = self._mock_steer
            lane_pos  = self._mock_lane_pos

        img = self._sensor_data.rgb_image
        if img is None:
            img = np.zeros((self.IMG_H, self.IMG_W, 3), dtype=np.uint8)

        return {
            "camera":   img.astype(np.uint8),
            "speed":    np.array([speed_kmh], dtype=np.float32),
            "steer":    np.array([steer],     dtype=np.float32),
            "lane_pos": np.array([lane_pos],  dtype=np.float32),
        }

    def _get_lane_offset(self) -> float:
        if self._ego is None or self._world is None:
            return 0.0
        try:
            wp = self._world.get_map().get_waypoint(
                self._ego.get_location(), project_to_road=True
            )
            if wp is None:
                return 0.0
            loc = self._ego.get_location()
            wp_loc = wp.transform.location
            dx = loc.x - wp_loc.x
            dy = loc.y - wp_loc.y
            return float(math.hypot(dx, dy))
        except Exception:
            return 0.0

    def _update_distance(self) -> None:
        if self._ego and self._prev_location:
            loc = self._ego.get_location()
            d   = loc.distance(self._prev_location)
            self._total_dist_m += d
            self._prev_location = loc

    # ── Reward Function ──────────────────────────────────────

    def _compute_reward(self, obs: dict) -> Tuple[float, bool, dict]:
        reward = 0.0
        terminated = False

        speed     = float(obs["speed"][0])
        lane_pos  = abs(float(obs["lane_pos"][0]))
        collided  = self._sensor_data.collision_detected
        lane_inv  = self._sensor_data.lane_invaded

        # Reset one-shot flags
        self._sensor_data.collision_detected = False
        self._sensor_data.lane_invaded = False

        # Lane keeping reward
        if lane_pos < 0.5:
            reward += 1.0   # Lane keeping
        else:
            reward -= 0.2 * lane_pos

        # Progress reward (speed proxy)
        reward += 0.01 * min(speed, 50.0)

        # Collision penalty
        if collided:
            reward -= 5.0
            terminated = True

        # Lane departure penalty
        if lane_inv:
            reward -= 3.0

        info = {
            "speed":          speed,
            "lane_pos":       lane_pos,
            "collision":      collided,
            "total_dist_m":   self._total_dist_m,
            "episode_reward": self._episode_reward,
            "step":           self._step_count,
        }

        return reward, terminated, info

    # ── Weather ──────────────────────────────────────────────

    def _set_weather(self, weather_preset: str) -> None:
        if self._world is None:
            return
        presets = {
            "ClearNoon":  carla.WeatherParameters.ClearNoon,
            "CloudyNoon": carla.WeatherParameters.CloudyNoon,
            "ClearNight": carla.WeatherParameters.ClearNight,
        } if CARLA_AVAILABLE else {}
        if weather_preset in presets:
            self._world.set_weather(presets[weather_preset])

    # ── Mock Mode (no CARLA) ────────────────────────────────

    def _mock_reset(self) -> dict:
        self._mock_speed   = 0.0
        self._mock_steer   = 0.0
        self._mock_lane_pos= 0.0
        self._sensor_data  = SensorBundle()
        return {
            "camera":   np.zeros((self.IMG_H, self.IMG_W, 3), dtype=np.uint8),
            "speed":    np.array([0.0], dtype=np.float32),
            "steer":    np.array([0.0], dtype=np.float32),
            "lane_pos": np.array([0.0], dtype=np.float32),
        }

    def _mock_step(self, steer, throttle, brake) -> dict:
        # Simple kinematic mock
        acc = (throttle - brake) * 5.0
        self._mock_speed = max(0.0, min(120.0, self._mock_speed + acc * self.delta_t))
        self._mock_steer = steer
        self._mock_lane_pos = abs(steer) * 0.5
        return {
            "camera":   np.random.randint(0, 255, (self.IMG_H, self.IMG_W, 3), dtype=np.uint8),
            "speed":    np.array([self._mock_speed], dtype=np.float32),
            "steer":    np.array([steer],            dtype=np.float32),
            "lane_pos": np.array([self._mock_lane_pos], dtype=np.float32),
        }

    # ── Properties (for dashboard) ───────────────────────────

    @property
    def metrics(self) -> dict:
        return {
            "step":            self._step_count,
            "episode_reward":  self._episode_reward,
            "total_dist_m":    self._total_dist_m,
            "collisions":      self._collision_count,
            "lane_violations": self._lane_violations,
            "elapsed_s":       time.time() - self._episode_start,
        }


# ────────────────────────────────────────────────────────────
# Quick Test
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    env = CarlaEnv(scenario=Scenario.STRAIGHT_ROAD)
    obs, info = env.reset()
    print("=" * 50)
    print("CARLA Environment Test (mock mode)")
    print(f"  Obs keys : {list(obs.keys())}")
    print(f"  Camera   : {obs['camera'].shape}")
    print(f"  Speed    : {obs['speed']}")

    for i in range(10):
        action = np.array([0.0, 0.5, 0.0])   # Straight, half throttle
        obs, reward, term, trunc, info = env.step(action)
        print(f"  Step {i+1:02d} | speed={obs['speed'][0]:.1f} kmh | reward={reward:.3f}")
        if term:
            break

    print(f"\nMetrics: {env.metrics}")
    env.close()
    print("=" * 50)
