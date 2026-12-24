from pathlib import Path

import pytest

from modules.processing.config_setup import load_solver_parameters
from modules.processing.load_dump import load_yml
from modules.scripts.mysave import RunConfig, TemplateResolver

FLOW = [("nse2-fem", e, m) for e in ("sv", "th") for m in ("", "mms", "cda")]
FLOW += [("nsv2-fem", e, m) for e in ("sv", "th") for m in ("", "mms", "cda")]
OTHER = [("comp2-fem", "sv", ""), ("comp2-fem", "th", ""), ("comp2-spec", None, "")]
OTHER += [(p, None, m) for p in ("h2-fem", "h2-spec", "nse2-spec", "nsv2-spec") for m in ("", "mms", "cda")]


@pytest.mark.parametrize("problem, elements, mode", FLOW + OTHER)
def test_every_problem_can_start(problem, elements, mode):
    """All files that mysave picks must exist and load, and the solver module must exist."""
    cfg = RunConfig(problem=problem, elements=elements, mms=mode == "mms", cda=mode == "cda")
    files = TemplateResolver.resolve(cfg)
    assert load_yml(files["user_settings"])
    assert load_yml(files["ufl"])
    assert isinstance(load_solver_parameters(files["solver"]), dict)
    assert Path(files["solver_path"].replace(".", "/") + ".py").exists()


@pytest.mark.parametrize("problem, elements, mode", FLOW)
def test_flow_settings_match_the_request(problem, elements, mode):
    cfg = RunConfig(problem=problem, elements=elements, mms=mode == "mms", cda=mode == "cda")
    settings = load_yml(TemplateResolver.resolve(cfg)["user_settings"])
    assert settings["elements"] == elements.upper()
    assert ("alpha" in settings) == (problem == "nsv2-fem")


def test_nse_and_nsv_use_the_same_flow():
    base = "modules/settings/user_expr/"
    assert load_yml(base + "nse_FEM.yaml") == load_yml(base + "nsv_FEM.yaml")
