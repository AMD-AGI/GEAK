The draft (`contract_stage.py draft`) and the final `stages.json` of a real MiMo-V2.6-Flash full_moe Contract
(run `runs_mkfast_e2e2_20261114_133550`, 2026-11-14): layer_architect merged the draft's `router` (router_topk)
into `experts_ar` and dropped its `moe_experts` request with `template_skip: "no template: the monolithic aiter
w4a16 MoE ..."`. Both requests derive on the draft's ports, so `template_keep_problems` (and with it check-refs
and finish) must refuse this contract (tests/test_contract_stage.py TemplateKeepTest).
