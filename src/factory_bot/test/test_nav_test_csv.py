"""nav_test's csv and send_controller parameters: where the rows go and what the goals say. No ROS graph."""
import csv
import json
from types import SimpleNamespace as NS

from factory_bot.nav_test import COLUMNS, DEFAULT_CSV, NavTest


def test_default_csv_is_the_results_file_used_before():
    assert DEFAULT_CSV == "~/factory_ws/results/gazebo_nav.csv"


def row(name, result="ARRIVED"):
    r = {k: None for k in COLUMNS}
    r.update(robot="robot1", name=name, algorithm="astar", controller="pure_pursuit", result=result,
             path_m=3.0, travel_s=12.5, blocked_count=0, replans=0)
    return r


def test_report_appends_to_the_csv_parameter_with_one_header(tmp_path, capsys):
    out = tmp_path / "new_folder" / "tour.csv"
    for rows in ([row("TOOL_CRIB")], [row("STORES"), row("HOME_1", "FAILED")]):
        NavTest.report(NS(rows=rows, csv_path=str(out), finished=False))
    with open(out, newline="") as f:
        got = list(csv.DictReader(f))
    assert [(r["name"], r["result"]) for r in got] == [("TOOL_CRIB", "ARRIVED"), ("STORES", "ARRIVED"),
                                                       ("HOME_1", "FAILED")]
    assert list(got[0]) == COLUMNS
    assert f"appended 2 rows to {out}" in capsys.readouterr().out


class Pub:
    def __init__(self):
        self.sent = []

    def get_subscription_count(self):
        return 1

    def publish(self, msg):
        self.sent.append(json.loads(msg.data))


def fake_nav_test(send_controller):
    """Just enough of a NavTest for tick(): one goal to STORES, the navigator idle."""
    log = NS(info=lambda *a, **k: None)
    return NS(finished=False, status={"state": "IDLE", "goal": {"seq": 4, "name": "HOME_1"}}, goal_pub=Pub(),
              waiting_for=None, next_goal=0, tour=["STORES"], seen_seq=0, sent_at=0.0, rows=[], timeout=270.0,
              robot="robot1", algorithm="astar", controller="pure_pursuit", send_controller=send_controller,
              get_logger=lambda: log, now=lambda: 10.0)


def drive_one_goal(send_controller):
    h = fake_nav_test(send_controller)
    NavTest.tick(h)                                   # sends the goal
    h.status = {"state": "ARRIVED", "goal": {"seq": 5, "name": "STORES", "algorithm": "none",
                                             "controller": "ppo_c", "travel_s": 20.0}}
    NavTest.tick(h)                                   # sees it finish
    return h


def test_goals_name_the_controller_by_default():
    h = drive_one_goal(True)
    assert h.goal_pub.sent == [{"goal": "STORES", "algorithm": "astar", "controller": "pure_pursuit"}]
    assert (h.rows[0]["result"], h.rows[0]["controller"]) == ("ARRIVED", "pure_pursuit")


def test_without_send_controller_the_navigator_decides_and_its_mode_is_recorded():
    h = drive_one_goal(False)
    assert h.goal_pub.sent == [{"goal": "STORES", "algorithm": "astar"}]
    assert (h.rows[0]["result"], h.rows[0]["controller"], h.rows[0]["travel_s"]) == ("ARRIVED", "ppo_c", 20.0)


def test_a_goal_the_navigator_never_started_records_no_controller():
    h = fake_nav_test(False)
    NavTest.tick(h)
    h.now = lambda: 500.0                             # past goal_timeout, the navigator still on seq 4
    NavTest.tick(h)
    assert (h.rows[0]["result"], h.rows[0]["controller"]) == ("TIMEOUT", None)
