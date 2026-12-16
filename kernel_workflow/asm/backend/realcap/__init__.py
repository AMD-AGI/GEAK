"""realcap — drive the agent's loop on a REAL captured dispatch (via Kerncap).

The agent's hardest gap was the **no-source launch-spec / buffer-size inference**
that `diffverify` works around with heuristics + guard pages. IntelliKit's
**Kerncap** removes that gap entirely: it intercepts a real dispatch and captures
the actual kernarg buffer, all device memory regions, the launch dims and the
HSACO. ``realcap`` wires that capture into our optimize loop:

    real app ──kerncap extract──▶ capture/ (real kernarg + memory + kernel.hsaco)
                                     │  our optimize (co2s recover → transform →
                                     │  patch | regen+relink)  ─▶ variant.hsaco
                                     ▼
                              kerncap validate (byte-exact on the REAL captured
                              memory) ─▶ PASS/FAIL  (the production-grade G3)

So the oracle here is the real captured output, and the inputs are the real
captured buffers — no inference. Requires `kerncap` installed (see
`design/third_party_intellikit.md` §B1) + a GPU.
"""

from . import correctness, harness_project, identity, kerncap, protocols, reports, session
from .identity import capture_identity
from .session import run_realcap_session

__all__ = [
    "capture_identity",
    "correctness",
    "harness_project",
    "identity",
    "kerncap",
    "protocols",
    "reports",
    "run_realcap_session",
    "session",
]
