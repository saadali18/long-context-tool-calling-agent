# Final presentation (20 Dec 2026)

The slide deck for our final presentation, copied from the live deck on 24 Dec 2026.

- View it online: https://claude.ai/artifact/FAZcB31GdZjwqkNEBjQg13
- PowerPoint: `A1_final_presentation.pptx` in this folder. Each slide is a full-size picture of the live slide, with the speaker notes included, so it looks exactly like the online deck but its text can't be edited. For an editable PowerPoint or a PDF, export from the online deck.

This folder holds the deck's source files: one HTML file per slide in `slides/`, the shared styles in
`deck.css`, and the slide order in `deck.json`. Each slide's speaker notes are in its `<aside>` block, with
the source of every number.

| # | Slide | File |
|---|---|---|
| 1 | A long-context tool-calling agent on a Raspberry Pi 5 | `cover.html` |
| 2 | An agent that keeps calling tools, on a small computer | `problem.html` |
| 3 | Long BFCL sessions, scored turn by turn | `measure.html` |
| 4 | Everything runs on the Pi | `architecture.html` |
| 5 | The baseline worked, but far too slowly | `baseline.html` |
| 6 | From 29 hours to about one hour | `journey.html` |
| 7 | Same model, 10× faster before any compression | `runtime.html` |
| 8 | 4-bit weights need our own importance matrix | `compression.html` |
| 9 | Trim tool outputs before the model reads them | `context.html` |
| 10 | A bigger model in 4 bits beat a smaller one in 16 | `size.html` |
| 11 | The final stack on the Pi | `results.html` |
| 12 | Every step: speed against accuracy | `pareto.html` |
| 13 | What we tried that didn't make the cut | `tried.html` |
| 14 | Demo | `demo.html` |

Backup slides, for questions:

| # | Slide | File |
|---|---|---|
| 15 | Every step, with its numbers (the per-change metric table) | `lineage.html` |
| 16 | Energy per session against accuracy | `pareto_energy.html` |
| 17 | Peak memory against accuracy | `pareto_memory.html` |
| 18 | Flash attention slows long conversations, so it's off | `flash.html` |

The numbers come from `docs/lineage.md` and the run folders in `results/`. Exceptions: the pruning Pi run (slide 13, Stats row L11) and the 4B flash attention and KV cache bench (slides 13 and 18). Those were measured on the Pi on 19–20 Dec, and their files are not in the repo yet.
