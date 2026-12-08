# Security

## What counts as a security issue

The engine reads model files. A model file is untrusted input, because people share them. Any of
these is a security bug:

- reading or writing out of bounds;
- a crash or hang caused by a crafted model file, prompt or token id;
- an allocation that does not match what the header declares (a valid header may ask for
  gigabytes; the loader then attempts that one allocation and reports "no memory");
- integer overflow in size calculations.

The loader checks every header field against the limits in `include/microllm/lm.h`, computes the
block size in 64-bit arithmetic and refuses blocks larger than half the address space (on the
32-bit PSP the `size_t` formulas would otherwise wrap), and checks the file length while reading. `tests/c/test_load_fuzz.c` runs truncated and corrupted files
under AddressSanitizer and UndefinedBehaviorSanitizer, and `build/test_size_guard` checks the size
guard with a smaller limit. Even so, a bug is possible, and reports
are welcome.

Not in scope:

- What a model *says*. The engine runs whatever weights you give it.
- The PSP's own security. The app is ordinary user-mode homebrew.

## Reporting

Please report privately through GitHub's "Report a vulnerability" button (Security tab of the
repository). Do not open a public issue for it. Include a model file or a prompt that shows the
problem, and the platform. You can expect an answer within 14 days. A fix and a credit (if you
want one) follow in the release notes.

Security reports are handled by the maintainer, [AllttA](https://github.com/AllttA).

## Supported versions

Only the latest release gets fixes.
