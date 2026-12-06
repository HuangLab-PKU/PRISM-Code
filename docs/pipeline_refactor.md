# PRISM pipeline consolidation

Target: retain exp20 PRISM46 numerical behaviour and make one supported route from stitched images or imported raw spots through calling and QC. Preserve the pinned NBT release and existing run receipts.

## Prior PRs and issues

- [x] #1 and #2 established the package and dependencies. #3 is the pinned publication snapshot. #4 is the public post-stitch scope and dependency guide.
- [x] #6 added standalone TIFF-plane, OME-TIFF and OME-Zarr input. Keep its readout and segmentation coverage.
- [x] #8 fixed config composition, separated filenames from table names and prohibited fabricated colour-space plots. Keep those safeguards. Issue #7 requires a complete raw-import to calling contract across dialects.
- [x] #9 added standard mappings, density and optional PR31/VIS model settings. #10 overlaps with #9 and adds the logs/archive layout. The integration branch contains #9 and the layout delta of #10, with original model defaults. Integrated baseline: 123 passed, 3 optional skips.
- [x] Issue #5: the GMM CLI completes with PoSTcode, torch and pyro imports blocked. Explicit PoSTcode selection reports the missing optional dependency.

## Implementation order and checks

1. [x] Channel identity and acquisition profiles. Logical chn01–chnNN
   reference the recorded optical setup and explicitly ordered decoding axes.
   A reusable acquisition profile supplies the instrument, light source,
   filters, dye and display RGB. Import copies raw data into canonical tables.
2. [x] Common automatic CLI. PRISM30 codebook GMM, PRISM31 and PRISM46 share
   orchestration, QC and receipts. VIS retains its separate five-bit numerical
   recipe and the shared command dispatches it to the optional PoSTcode backend.
   PRISM64 is a separate explicit 21 × 3 + 1 codebook profile.
3. [x] Mapping and directories. One mapping per method, standard spot IDs,
   position, target and probability. Readout contains the delivered tables,
   logs hold receipts, and archive retains fitting intermediates.
4. [x] Manual choice. The separate browser editor exported a gate on an actual
   raster. Applying it selected 7,654 points in a separate manual mapping.
   Unit tests reject overlap and source drift. The editor rendered at desktop
   and phone widths with no console errors.
5. [x] Bounded real-data replay. Two independent runs on the same 40,000
   recent PRISM46 raw spots gave 30,471 identical mapping rows and six
   byte-identical gate PNGs. A 40,000-spot public embryo sample passed the
   PRISM30 ingest, fit, annotate and validation stages. These compare technical
   output and do not establish biological equivalence to a manual assignment.
6. [ ] PRISM64 biological and historical qualification. The synthetic fixture
   verifies the 64 codewords and missing posterior on the physically separate
   pure-layer calls. Historical runs use more than one optical recipe and
   threshold. Bind the selected run's actual calibration to its acquisition
   profile before qualifying the new automatic fit on it.
7. [ ] Release disposition. Preserve the NBT tag. The integrated candidate
   replaces the overlapping #9/#10 changes once reviewed and links the two
   issue fixes. A GitHub merge or tagged release is recorded independently.

The final local regression passed 128 tests with 3 optional skips. The candidate
is recorded in [draft PR #11](https://github.com/HuangLab-PKU/PRISM-Code/pull/11).
PRs #9 and #10 are closed as superseded with their source branches preserved.
Issues #5 and #7 are linked for closure when the replacement merges.

### Hosted review acceptance

Claude reviewed the automatic scientific and provenance contracts. Gemini
reviewed gate selection, server isolation, operator workflow and visual
hierarchy. The candidate now validates PRISM30 grade words, snapshots the
configured acquisition, records imported source hashes and checks default
stage predecessor pins. The gate server filters exactly the displayed spot
population, checks overlap, and downloads an independent, source-bound result.
The hosted editor can change the layer cuts and render the resulting density
without changing the automatic run.

The extended regression passed 134 tests with 3 optional skips. On a full
exp20 run with 697,188 displayed spots on the first layer, loopback preview
times in milliseconds were 25/41 for a narrow moving gate, 142/172 for a wide
moving gate, 36/58 for 12 previously drawn gates, and 180/205 for changes to
a layer cut. Each pair is the median and upper sample estimate over ten
requests after two warmups. Remote network latency and large downloads are
separate from this measurement.
