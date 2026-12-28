"""MKPROD skills text: Direct / Optimize / handback / roles say which speed number is which (vs seed; vs native in the
run regime; vs native in the production regime = report-only deployment number)."""
import os

from conftest import LA


# ------------------------------------------------------------------------------------------------------------------
# skills text: which number is which
# ------------------------------------------------------------------------------------------------------------------

def _t(rel):
    with open(os.path.join(LA, rel)) as fh:
        return " ".join(fh.read().split())


def test_skills_text_names_the_three_numbers():
    d = _t("skills/layer-direct/SKILL.md")
    assert "vs native **in the run regime**" in d and "**production regime**" in d and "report-only" in d
    assert "`--prod-timing`" in d and "MK_PROD_TIMING_DRY=1" in d
    o = _t("skills/layer-optimize/SKILL.md")
    assert "**vs the seed**" in o and "**vs native in the run regime**" in o and "**vs native in the production regime**" in o
    h = _t("skills/layer-optimize/references/handback.md")
    assert "`speedup_vs_native_prod`" in h and "MKPROD-2" in h and "stays `not_run` / `required`" in h
    p = _t("skills/layer-optimize/pitfalls.md")
    assert "it does not replace the A/B: MKPROD-2" in p and "| O-11 |" in p
    assert "never decide" in _t("roles/optimize.md") and "prod_timing" in _t("SKILL.md")

