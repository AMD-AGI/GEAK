# Skill: 2–8 decode rows in the same layer kernel

Relevant to every width > 1 in `WIDTHS`, and to every `target_verify` case of `CASES` (T = R x Q token rows; what
each row reads and when is in `verify_rows.md`). Draft: measure each design against native at every width.

## When
The workload runs concurrent decode steps (several requests) or speculative verify steps (Q tokens per request),
and those steps set the tail latency while only the 1-row path runs in the kernel. Polishing width 1 does not move
that metric. Requests may have different contexts (`ctx_list`, `_mix` cases): every row has its own sequence
length, block-table row and position.

## Two designs
- **Rows as MFMA B columns.** Shared-weight GEMVs (QKV, o_proj, dense MLP) load each weight tile once for all
  rows; attention by (row, KV head) for sliding-window layers and a share of the CTAs per row for full
  attention; experts by (row, top-k slot, chunk of the intermediate dim) over all CTAs, the next task's loads
  in flight; row vectors read coalesced into LDS. Shares weight reads without extra registers per row.
- **Block groups.** The CTAs split into NR groups (rows rounded up to a power of two), each group runs the 1-row
  flow for its row with per-row mailboxes. Simple, but every group re-reads the dense weights, so it loses as
  the row count grows unless those reads hit L2 (`xcd_placement.md`).

## Recipe items
1. **Long-context attention CTAs by context length** over all CTAs (with a minimum per row), not a fixed share
   per row group: otherwise one long row runs on a few CTAs while the rest wait.
2. **XCD-aware order** for block groups: the same index in every group on the same XCD.
3. **Padded rows return early:** graphs pad to the next captured size; a padded row (e.g. KV slot −1) should
   exit at once.
4. **Pairs of rows can share reductions and barriers** (norm, expert down), with the next pair's weights and
   inputs in flight.
5. A row's output must be bit-identical whatever row index it gets (unittest).
6. **Verify rows share a request.** The Q rows of one request read the same KV prefix and the same block-table
   row: attention by (request, KV head) can load each prefix tile once for its Q rows (an MFMA with Q query
   columns), then mask per row (`position + 1`); the in-block rows follow `verify_rows.md`.

## Pitfalls
- Sharing weight reads across rows inside a group design can push past the VGPR cap; the B-column design
  avoids it.
- Next-round expert prefetch is a spill risk at the VGPR cap.
- Measure each design at every width, against native at short and long context, before choosing it. Every
  frozen width and (phase, T, Q) case must run on the kernel (the census times all of them,
  `roles/optimize.md` hard gate 2): a slow width is optimized, not routed native.

## Check
Standalone per-width step time vs native at the same number of concurrent requests and several contexts; a
mixed long + short row case; for a verify task, every (T, Q) of `CASES` against native verify at the same R.
