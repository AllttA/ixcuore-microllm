# Contributing

Thank you for looking. This is a small project, and every port, measurement and fix shows.

## Before you start

- **Ports and kernels:** read [docs/PORTING.md](docs/PORTING.md).
- **Benchmark results from real hardware** are as welcome as code. Open a "Benchmark result"
  issue and paste `RESULTS.TXT` or the `microllm bench` output. Say what machine, clock, compiler
  and date.
- **Bigger changes:** open an issue first, so we can agree on the approach before you spend time
  on it.

## Rules the code follows

1. **Portable C11 in `src/`.** No OS calls, no threads and no allocation per token. Platform code
   goes under `platforms/<name>/`, and fast kernels go behind the platform's `#ifdef`, next to the
   scalar reference, which stays reachable at run time.
2. **Warnings are errors.** `-Wall -Wextra -Wpedantic -Werror -Wshadow -Wstrict-prototypes` on
   desktop, `-Wall -Wextra -Werror` on the PSP.
3. **Results don't change by accident.** `make test` checks the greedy tokens measured on a
   physical PSP-3000. A change that alters arithmetic, such as a new accumulation order or a
   faster `expf`, must say so and explain why the new results are right. For example, compare
   against PyTorch with `tests/python/test_parity.py`.
4. **Speed claims need a measurement.** Give before and after on the same machine, the command,
   and where it ran: real hardware, an emulator, or a PC. Emulator timings are not hardware
   timings.
5. **No trained weights or datasets in the repository.** [models/README.md](models/README.md) says
   how to offer a model.

## Checks to run

```sh
make && make test                                   # C tests under ASan + UBSan
pip install -r training/requirements.txt
python -m unittest discover -s tests/python         # C against PyTorch and SentencePiece
make psp                                            # if you have pspdev
```

On Windows with WSL, build in WSL and run the Python tests from Windows with
`MICROLLM_LAUNCHER="wsl -d <distro>"` set.

## Pull requests

- Keep each pull request to one change, and describe what you measured.
- Add or update a test for any change in behaviour.
- By contributing you agree that your work is released under the MIT licence of this project.

## Conduct

Be kind and assume good intent. Talk about code and measurements, not people. Harassment is not
accepted. The maintainer, [AllttA](https://github.com/AllttA), may remove comments or contributors that break this.
