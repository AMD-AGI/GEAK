# Custom GPU Architecture Configs

Product-scoped GPU ceiling JSON files for `stages.roofline.params.arch_json` in TraceLens
`tl-only` mode (see `geakx/config/default.json` and `geakx/stages/roofline/README.md`).

These files live outside `geakx/stages/roofline/kernel-roofline/` so the vendored roofline
skill stays byte-identical (`MANIFEST.kernel-roofline.json`, `geakx/PRINCIPLES.md` R7).

## Conventions

- **Product-scoped, never bare ISA**: Do not commit a bare `gfx1201.json` or similar ISA-only
  file when multiple SKUs share an ISA with different CU counts or peak rates.
- **Explicit provenance**: Always populate `source` distinguishing un-derated public datasheet
  ceilings from locked-clock microbench measurements (see
  `geakx/stages/roofline/kernel-roofline/assets/README.md`).
- **Omit unsupported data types**: Leave out `matrix_*` keys that do not exist in hardware
  (for example, `matrix_fp4` and `matrix_fp6` on RDNA4).

## Usage

Reference a file from a scenario config or CLI override:

```bash
python3 geakx/run.py --config <scenario.json> \
  --set stages.roofline.params.arch_json=geakx/config/arch/R9700.json
```
