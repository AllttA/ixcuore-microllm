**What this changes**

**How it was checked**
- [ ] `make && make test` pass
- [ ] `python -m unittest discover -s tests/python` pass (if the network, export or tokenizer changed)
- [ ] `make psp` builds (if `src/` or `platforms/psp` changed)

**Measurements** (before / after, same machine; say whether it was hardware, an emulator or a PC)

**Does it change results?** (greedy tokens, logits): no / yes, because ...
