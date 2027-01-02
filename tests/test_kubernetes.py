"""The files in deploy/kubernetes, against the programs that they start."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
FOLDER = Path(__file__).parent.parent / "deploy" / "kubernetes"


@pytest.fixture(scope="module")
def parts():
    every = yaml.safe_load_all((FOLDER / "flux.yaml").read_text())
    return {(x["kind"], x["metadata"]["name"]): x for x in every}


def pod(part):
    return part["spec"]["template"]["spec"]


@pytest.mark.parametrize("name", [("StatefulSet", "server"), ("Deployment", "router")])
def test_the_programs_know_their_options(parts, name):
    program, *options = pod(parts[name])["containers"][0]["args"]
    usage = subprocess.run(
        [sys.executable, "-m", program, "--help"],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ | {"PYTHONPATH": str(FOLDER.parent.parent / "src")},
    ).stdout
    for option in options:
        if option.startswith("--"):
            assert re.search(rf"{option.split('=')[0]}\b", usage), option


def test_routers_know_every_server_that_can_exist(parts):
    args = pod(parts["Deployment", "router"])["containers"][0]["args"]
    known = [x for x in args if x.endswith(":8000")]
    service = parts["StatefulSet", "server"]["spec"]["serviceName"]
    assert known == [f"server-{i}.{service}:8000" for i in range(len(known))]
    assert parts["StatefulSet", "server"]["spec"]["replicas"] <= len(known)


def test_nobody_is_killed_before_its_answers_have_ended(parts):
    """Kubernetes counts from when it asks a pod to end, so what the pod does first counts, too."""
    router = pod(parts["Deployment", "router"])
    args = router["containers"][0]["args"]
    grace = next(float(x.split("=")[1]) for x in args if x.startswith("--grace="))
    before = router["containers"][0]["lifecycle"]["preStop"]["sleep"]["seconds"]
    assert before > 0 and before + grace < router["terminationGracePeriodSeconds"]
    assert pod(parts["StatefulSet", "server"])["terminationGracePeriodSeconds"] > 60 + 5


def test_services_and_budgets_find_their_pods(parts):
    labels = [
        parts[x]["spec"]["template"]["metadata"]["labels"]
        for x in (("StatefulSet", "server"), ("Deployment", "router"))
    ]
    for (kind, _), part in parts.items():
        if kind in ("Service", "PodDisruptionBudget"):
            wanted = part["spec"]["selector"]
            assert wanted.get("matchLabels", wanted) in labels


def test_the_port_of_the_cluster_is_the_one_outside(parts):
    cluster = yaml.safe_load((FOLDER / "kind.yaml").read_text())
    inside = cluster["nodes"][0]["extraPortMappings"][0]["containerPort"]
    assert parts["Service", "router"]["spec"]["ports"][0]["nodePort"] == inside
