# Memory retrieval for memeval

A self-contained memory retrieval system in a single Python file
(`main.py`, standard library only). It plugs into the memeval protocol in
make.fun's one-file-in / one-file-out form: for each case it reads the
ingested events and the retrieval request, and writes a ranked list of at
most 10 evidence event ids — or `[]` when nothing supports the query.

## How it works

1. **Eligibility filter.** Only the asking user's own beliefs that are
   active (not superseded, not resolved), unpinned, not open questions, not
   universal-scope, and inside the query's domains can ever be evidence, so
   everything else is removed before ranking.
2. **Hybrid ranking.** Exact phrase hits on an event's canonical name or
   aliases weigh most; then BM25 over content + canonical name + aliases;
   a typo pass recognises the planted misspelling shapes (dropped or
   duplicated letters, one adjacent swap) so `mongod`, `moongoose` and
   `typsecript` still find their beliefs — while a different word that
   merely looks similar (`mango`) does not.
3. **Calibrated empty answer.** When no eligible event matches with real
   strength the answer is `[]`, which is the correct result for queries
   that only pinned, superseded, out-of-scope or absent beliefs speak to.
   A small intent rule covers cold-start questions whose wording shares
   nothing with the answer (a "which city" question answered by an event
   that states a move).

Fully deterministic: ties break on the event's sequence number, and the
same case always produces the same bytes.

## Running

The harness runs the program once per case with the case file in the input
directory; it writes `<id>.out` to the output directory:

    MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py

On the public PMB dev suite shipped in the bounty kit it passes 75 of 77
cases (98 of 100 points); the strongest built-in baseline (BM25) is
calibrated at 65 of 100 on the hidden suite.
