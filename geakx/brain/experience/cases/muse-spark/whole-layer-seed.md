# Choosing a whole-layer starting implementation

Origin: `muse-spark`. Local MI355X measurements. The implementation comparison was a retrospective after blind search.

A correctness-qualified prototype delivered the real layer outputs and KV writes. With the preceding layer and the next projection in the timed graph, it took 1,661 and 2,128 µs at one and two active requests. The deployed path took 379 and 442 µs. Four hours of search reduced the equally weighted chain time from 1,894 to 451 µs. The deployed control in that last comparison took 409 µs.

Later, two genuine two-request inputs were replayed on eight GPUs with identical inputs and weights for each implementation. At the complete single-layer interface the final in-house kernel took 331 and 345 µs against 156 and 151 µs for the port. The port split each expert's intermediate channels across ranks and quantized activations. The in-house path mostly distributed complete experts and retained BF16 activation arithmetic. The timings measure those choices together.

The port passed intermediates between adjacent layers and covered 60 of 62 target layers and all five draft layers. At fixed launch policy it moved full-hour P90 from 256.17 to 382.61 tok/s/user and output from 337.29 to 422.53 tok/s. The final in-house path covered one layer at two active requests. Against its own same-host 15-minute control, P90 fell 15.37% and output fell 2.03%. These windows and numerical contracts differ.

**Transfer test.** If the seed is slow, compare where each allowed implementation spends time on the same routed tokens, from expert projection through cross-rank combination. If a saving relies on a new layout, include the next consumer. Check the launch method in the serving graph when a local saving disappears. Independent arm changes need separate measurements before assigning them a share of the gain. [Measurement origins and checksum anchors](../../raw/muse-mono-seeds-20261211.json)

In the later 12-hour blind run the ordinary hour reached 250.79 P90 and 373.17 output tokens/s.
The single-layer candidate lost 4.57% P90 against its same-hook control in 180 seconds.
For the two-layer candidate, 15 equal-length turns fell from 300.00 to 282.32 P90.
The earlier 2.11–2.28× layer comparison involved a different candidate binary.
Pair results with the binary that actually served the requests before assigning a kernel gap.

The retrospective added two whole-layer probes with the same eight-way split of each
expert's intermediate channels. Both retain the existing consumer and combine down
partials in rank order before per-expert normalization. One keeps BF16 activations;
the other uses block-scaled activations. CPU checks covered all 256 experts and 32
routed picks. Both compiled for gfx950. Their GPU correctness, timing and serving gains
are open. The archived input layout can be regenerated from the frozen EP weights.
For a blind run this reference-informed material belongs with the evaluator.
[Source changes](assets/whole-layer-tp8-experts.patch) · [Evidence, source parents and test entries](../../raw/muse-expert-partition-review-20261212.json)
