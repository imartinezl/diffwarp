---
title: "Benchmarks"
description: "What has been measured, on which machine, and how to read it: what each chart says and what it does not."
---

What the library costs, how exact it is and how it compares with other ways of doing the same. Every page ends with what its numbers say and, with the same weight, what they do not.

## The pages

| Page | The question |
|---|---|
| [Comparing the families](./families/) | With the same number of parameters, what does each family cost, and how accurate is it? |
| [Which parameters are recovered](./parameters/) | Why does gradient descent find a warp with some parameters and not with others? |
| [Memory, and the measurement of FG-CPAB](./memory/) | How much memory and time does an evaluation take, against other libraries? |
| [BoxWarp against scaling and squaring](./box-warp/) | What does an exact inverse cost in two and three dimensions? |
| [TriangleWarp against fixed steps](./triangle-warp/) | What does the flow with no steps cost, and what do the steps lose? |

## How to read them

- **Every chart can be read as a table.** Under each one, "The numbers" opens the table of what it draws. With the pointer over a chart, or with the Tab and arrow keys, it reads out the numbers of a row or of a place along its axis.
- **Many axes are logarithmic**, because the numbers of one chart often differ by a thousand times or more. On those axes the marks are points and not bars: the length of a bar would mean nothing. Each chart says which kind of axis it has.
- **The switches above a chart** change what it shows: another machine, another size, another measure.

## Where the numbers come from

Each page gives the command that made its numbers. The repository keeps the output of one run of each in `benchmarks/results/`, and the charts are drawn from those files: no number of a chart has been typed in.

| What | Where and when |
|---|---|
| The families, the parameters, `BoxWarp`, `TriangleWarp` | An Apple Silicon laptop, 6 CPU threads and its GPU, PyTorch 2.15; 8 and 9 December 2026 |
| Memory and the measurement of FG-CPAB, on the CPU | The same laptop; the rows of `gradient="kernel"` on 13 December 2026 |
| The same, on a GPU | A Tesla T4 in a Google Colab session, PyTorch 2.14.1, CUDA 13.0; 13 December 2026 |
| The same in two and three dimensions, on a GPU | A Tesla T4 in a Google Colab session, PyTorch 2.14.1, CUDA 13.0, against FG-CPAB `542b20c`; 26 December 2026 |

## What these numbers are not

Everything was measured once or a few times, on one laptop and one rented GPU, some of it while the machine did other work. The pages say where that matters. Times on another machine will differ. What should carry over is how the rows of a chart compare with each other.
