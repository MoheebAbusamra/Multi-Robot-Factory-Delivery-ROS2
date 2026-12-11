"""The fleet manager's navigation mode (controller) reaching the navigators. No ROS graph, no simulation."""
import importlib
import json
import sys
import types
from types import SimpleNamespace as NS

import pytest

from factory_bot.controllers import make_follower
from factory_bot.navigation_policies import POLICY_MODES
from factory_bot.navigator import Navigator
from factory_bot.scheduler import Job


@pytest.fixture(scope="module")
def fm():
    """factory_bot.fleet_manager. Where Nav2 is not installed (e.g. the WSL test box) its LoadMap import
    is stood in for while these tests run only; other test modules still see the real situation."""
    try:
        importlib.import_module("nav2_msgs.srv")
        have_nav2 = True
    except ModuleNotFoundError as missing:
        if not (missing.name or "").startswith("nav2_msgs"):
            raise
        have_nav2 = False
    if have_nav2:
        yield importlib.import_module("factory_bot.fleet_manager")
        return
    srv = types.ModuleType("nav2_msgs.srv")
    srv.LoadMap = type("LoadMap", (), {})
    pkg = types.ModuleType("nav2_msgs")
    pkg.srv = srv
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "nav2_msgs", pkg)
        mp.setitem(sys.modules, "nav2_msgs.srv", srv)
        sys.modules.pop("factory_bot.fleet_manager", None)
        try:
            yield importlib.import_module("factory_bot.fleet_manager")
        finally:                                  # forget the module imported with the stand-in
            sys.modules.pop("factory_bot.fleet_manager", None)
            vars(sys.modules["factory_bot"]).pop("fleet_manager", None)


def fleet(fm, controller=""):
    """Just enough of a FleetManager for its job intake and goal sending; goals are captured."""
    sent, errors = [], []
    params = {"algorithm": "astar", "controller": controller, "emergency_speed": 0.4, "emergency_kit": "TOOL_CRIB"}
    h = NS(robots={"robot1": {"state": "IDLE", "job": None, "status": None, "suspended": None,
                              "target": None, "sent_seq": 0}},
           goto={"robot1": NS(publish=lambda msg: sent.append(json.loads(msg.data)))},
           params=params, get=lambda key: params[key], jobs=[], counter=0,
           stations={"STORES": {}, "QC_LAB": {}, "TOOL_CRIB": {}, "ASSEMBLY_A": {}},
           now=lambda: 5.0, allocate=lambda now: None, sent=sent, errors=errors,
           get_logger=lambda: NS(info=lambda *a, **k: None, warn=lambda *a, **k: None,
                                 error=lambda msg, *a, **k: errors.append(msg)))
    h.send = lambda robot, station: fm.FleetManager.send(h, robot, station)
    return h


def navigator_reads(request):
    """What a navigator launched with the defaults (A* + Pure Pursuit) makes of the fleet's goal."""
    h = NS(stations={"STORES": {"x": 1.0, "y": 2.0}, "TOOL_CRIB": {"x": 3.0, "y": 4.0}},
           get=lambda key: {"algorithm": "astar", "controller": "pure_pursuit"}[key])
    return Navigator.parse_goal(h, json.dumps(request))


def test_default_goal_is_unchanged_and_the_navigator_keeps_its_own_controller(fm):
    assert fm.goto_request("STORES", "astar") == {"goal": "STORES", "algorithm": "astar", "priority": "routine"}
    job = Job("J1", "STORES", "QC_LAB", "urgent")
    assert fm.goto_request("STORES", "astar", job) == {"goal": "STORES", "algorithm": "astar", "priority": "urgent"}
    goal = navigator_reads(fm.goto_request("STORES", "astar", job))
    assert (goal["algorithm"], goal["controller"]) == ("astar", "pure_pursuit")


def test_emergency_goal_keeps_its_speed_and_carries_the_fleet_controller(fm):
    job = Job("E1", "TOOL_CRIB", "QC_LAB", "emergency")
    request = fm.goto_request("TOOL_CRIB", "astar", job, "ppo", 0.4)
    assert request == {"goal": "TOOL_CRIB", "algorithm": "astar", "priority": "emergency", "speed": 0.4,
                       "controller": "ppo"}
    goal = navigator_reads(request)
    assert goal["controller"] == "ppo" and goal["speed"] == 0.4 and goal["priority"] == "emergency"


def test_a_jobs_own_controller_wins_over_the_fleets(fm):
    assert fm.goto_request("STORES", "astar", Job("J1", "STORES", "QC_LAB", controller="pso_c"),
                           "ppo")["controller"] == "pso_c"
    assert fm.goto_request("STORES", "astar", Job("J2", "STORES", "QC_LAB"), "ppo")["controller"] == "ppo"
    assert fm.goto_request("HOME_1", "astar", None, "double_dqn")["controller"] == "double_dqn"   # going home


def test_navigation_modes_are_exactly_what_the_navigator_accepts(fm):
    assert set(fm.NAVIGATION_MODES) == {"pure_pursuit", "pid"} | set(POLICY_MODES)
    for name in ("pure_pursuit", "pid"):
        assert make_follower(name) is not None
    for name in ("double_dqn", "ppo", "pso", "double_dqn_c", "ppo_c", "pso_c", "double_dqn_rust", "ppo_rust",
                 "pso_rust", "gap", "hybrid_ppo", "hybrid_pso_rust", "ppo_tuned", "double_dqn_c_tuned",
                 "hybrid_ppo_rust_tuned"):
        assert fm.check_controller(name) == name


@pytest.mark.parametrize("name", ["teleport", "PPO", "astar", "pure pursuit", True])
def test_unknown_controllers_are_rejected(fm, name):
    with pytest.raises(ValueError, match="unknown controller"):
        fm.check_controller(name)


def test_empty_controller_means_each_navigators_own(fm):
    assert fm.check_controller("") == ""


def test_fleet_send_default_omits_the_controller(fm):
    h = fleet(fm)
    h.robots["robot1"]["job"] = Job("J1", "STORES", "QC_LAB")
    fm.FleetManager.send(h, "robot1", "STORES")
    assert h.sent == [{"goal": "STORES", "algorithm": "astar", "priority": "routine"}]
    assert h.robots["robot1"]["target"] == "STORES"


def test_fleet_send_forwards_the_fleet_controller_on_every_leg_including_home(fm):
    h = fleet(fm, "ppo_c")
    fm.FleetManager.send(h, "robot1", "HOME_1")                            # RETURNING: no job
    h.robots["robot1"]["job"] = Job("J1", "STORES", "QC_LAB")
    fm.FleetManager.send(h, "robot1", "STORES")
    assert [g["controller"] for g in h.sent] == ["ppo_c", "ppo_c"]


def test_fleet_controller_changed_to_nonsense_while_running_falls_back_to_the_navigators_own(fm):
    h = fleet(fm)
    h.params["controller"] = "warp_drive"                                  # e.g. ros2 param set
    fm.FleetManager.send(h, "robot1", "STORES")
    assert "controller" not in h.sent[0] and "unknown controller 'warp_drive'" in h.errors[0]


def test_delivery_request_controller_is_kept_with_the_job_and_sent_with_its_legs(fm):
    h = fleet(fm, "ppo")
    fm.FleetManager.on_request(h, NS(data=json.dumps({"pickup": "STORES", "dropoff": "QC_LAB",
                                                     "controller": "double_dqn"})))
    fm.FleetManager.on_request(h, NS(data=json.dumps({"pickup": "STORES", "dropoff": "QC_LAB"})))
    assert [j.controller for j in h.jobs] == ["double_dqn", ""]
    fm.FleetManager.start(h, "robot1", h.jobs[0], 5.0, 3.0)
    assert h.sent[-1]["controller"] == "double_dqn" and h.sent[-1]["goal"] == "STORES"
    h.robots["robot1"]["job"] = h.jobs[1]
    fm.FleetManager.send(h, "robot1", "QC_LAB")
    assert h.sent[-1]["controller"] == "ppo"                               # no override: the fleet's


def test_delivery_request_with_an_unknown_controller_is_rejected(fm):
    h = fleet(fm)
    fm.FleetManager.on_request(h, NS(data=json.dumps({"pickup": "STORES", "dropoff": "QC_LAB",
                                                     "controller": "autopilot"})))
    assert h.jobs == [] and "bad delivery request" in h.errors[0]


def test_emergency_call_controller_reaches_the_navigator_and_bad_ones_are_rejected(fm):
    h = fleet(fm)
    fm.FleetManager.on_emergency(h, NS(data=json.dumps({"station": "ASSEMBLY_A", "controller": "hybrid_ppo"})))
    job, = h.jobs
    assert (job.priority, job.pickup, job.controller) == ("emergency", "TOOL_CRIB", "hybrid_ppo")
    fm.FleetManager.start(h, "robot1", job, 5.0, 3.0)
    assert h.sent[-1] == {"goal": "TOOL_CRIB", "algorithm": "astar", "priority": "emergency", "speed": 0.4,
                          "controller": "hybrid_ppo"}
    assert navigator_reads(h.sent[-1])["controller"] == "hybrid_ppo"
    fm.FleetManager.on_emergency(h, NS(data=json.dumps({"station": "ASSEMBLY_A", "controller": "rocket"})))
    assert len(h.jobs) == 1 and "bad emergency call" in h.errors[-1]


def test_a_delivery_resumed_after_an_emergency_keeps_its_own_controller(fm):
    h = fleet(fm, "pid")
    held = Job("J1", "STORES", "QC_LAB", state="PICKED", controller="pso")
    h.robots["robot1"].update(state="TO_DROPOFF", job=Job("E1", "TOOL_CRIB", "ASSEMBLY_A", "emergency"),
                              suspended=held)
    fm.FleetManager.make_idle(h, "robot1", 9.0)
    assert h.robots["robot1"]["job"] is held and h.sent[-1]["goal"] == "QC_LAB"
    assert h.sent[-1]["controller"] == "pso"


def test_job_controller_defaults_to_the_fleets_and_positional_jobs_still_work():
    job = Job("J1", "STORES", "QC_LAB", "urgent", 2.0)
    assert (job.priority, job.created, job.controller) == ("urgent", 2.0, "")


class MapLoading(Exception):
    pass


def start_fleet_manager(fm, monkeypatch, controller):
    """The real constructor, stopped at map loading (as in test_map_selection)."""
    from rclpy.node import Node
    values = {}

    def declare(self, name, default):
        values[name] = controller if name == "controller" else default
        return NS(value=values[name])

    def load(*args):
        raise MapLoading
    monkeypatch.setattr(Node, "__init__", lambda self, *a, **kw: None)
    monkeypatch.setattr(Node, "declare_parameter", declare)
    monkeypatch.setattr(Node, "get_parameter", lambda self, name: NS(value=values[name]))
    monkeypatch.setattr(fm, "resolve_map_yaml", lambda path: path)
    monkeypatch.setattr(fm.PlanningGrid, "from_files", staticmethod(load))
    fm.FleetManager()


def test_fleet_manager_refuses_to_start_with_an_unknown_controller(fm, monkeypatch):
    with pytest.raises(ValueError, match="unknown controller 'ppo2'"):
        start_fleet_manager(fm, monkeypatch, "ppo2")


@pytest.mark.parametrize("controller", ["", "pure_pursuit", "ppo", "double_dqn_rust"])
def test_fleet_manager_starts_with_a_known_or_empty_controller(fm, monkeypatch, controller):
    with pytest.raises(MapLoading):                                        # got past the check, to the map
        start_fleet_manager(fm, monkeypatch, controller)
