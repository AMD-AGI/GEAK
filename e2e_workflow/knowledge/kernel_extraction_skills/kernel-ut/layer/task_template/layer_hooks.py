"""Layer task hook module (AGENT-WRITTEN method; judged, never trusted).

The rank runtime (mk_ut/rank_exec.py, mk_ut/harness_lib.py, mk_ut/leg_runner.py) calls the functions below
under these exact names (the OLD cases.py protocol). Start from layer/examples/<family>/<framework>/layer_hooks.py
and the ported method package layer/examples/<framework>/hooks/ (copy it to <task>/hooks/), then adapt the
framework-interface helper to the installed version. See references/layer-ut.md section "The hook module".

Every task file this module imports must be pinned (meta.integrity) and locked; never write cases.json,
reference_io/, verdict/ from here; never import the judge's verify code.
"""


def _todo(name):
    raise NotImplementedError(f"layer_hooks.{name}: not written yet (references/layer-ut.md, layer/examples/)")


# -- rank protocol (required) ------------------------------------------------------------------------------
def setup(h, meta, rank, world):
    """Build the layer + KV pools on this rank. Generation mode (mk_ut.synth_ref.may_generate()): build the live
    reference through the pruned prefix and save it with mk_ut.synth_ref.save(); else load it (synth_ref.load_for)."""
    _todo("setup")


def teardown():
    pass


def call(args):
    _todo("call")


def compare_call(args):
    """call + the compare aux of meta.compare.form (decoder_residual: stream_in, router gaps, alt branch)."""
    _todo("compare_call")


def capture_context():
    _todo("capture_context")


def eager_cases(h, meta):
    _todo("eager_cases")


def sequence_cases(h, meta):
    _todo("sequence_cases")


def kv_write_cases(h, meta):
    _todo("kv_write_cases")


def kv_written(args):
    _todo("kv_written")


def kv_format():
    _todo("kv_format")


def timing_cases(h, meta):
    _todo("timing_cases")


def random_shapes(h, meta):
    _todo("random_shapes")


def independence_pair(h, meta):
    _todo("independence_pair")


def replay(h, meta):
    _todo("replay")


def informative(out, with_alt=True):
    return True


def screen_note():
    return {"reasons": [], "topk": None}


def replay_draws_spec(h, meta):
    _todo("replay_draws_spec")


def set_draw_seeds(replay=None):
    pass


# -- judge entries (new) -----------------------------------------------------------------------------------
def kv_rows(layer, args, kwargs):
    """{pool: (storage tensor, dim, LongTensor index)} of the rows THIS forward writes (skip_kv_write controls)."""
    _todo("kv_rows")


def locate(model, layer_index):
    """The layer instance the deployment calls at that index (native witness, record-only in S1)."""
    _todo("locate")


def probe_sequences(env, kind, phase, steps):
    """Module B (S3) probe sequences: single / cached / fresh (+ tv_* for target_verify)."""
    _todo("probe_sequences")
