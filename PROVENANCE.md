# Provenance log, gabbro-passive

Updated 2026-11-16 20:38 MST

Running record of every external source consulted, per module, for
this repository. Updated in the same PR as the code that consulted
it. See `CLEANROOM.md` here and the core's `CLEANROOM.md` sect. 2
for the permitted sources.

Format per entry, the core's:

```
### <module or file path>
- source:      <paper / spec / standard / repo (with license)>
- consulted:   <YYYY-MM-DD>
- by:          <contributor>
- what:        <what fact or method was extracted>
- copied?:     <no; or "yes, verbatim, under <license>, at path X">
```

The log starts 2026-09-15. The entries marked *reconstructed* cover
work that landed before it, and are written from the spec, the
tools' `references`, and the commit record; the author of that work
confirms them or adds what the record does not show.

---

## Phase 7

### docs/specs/xcorr-v1.md, tools/xcorr/, tests/test_xcorr.py (reconstructed)
- source:    the core's docs/design/cwp-cteam-audit.md ("The xcorr
             line" and its continuation) and the maintainer's
             target-design directive of 2026-09-14; the literature
             of the spec's sect. 10 Algorithm lines: Girard (2019),
             UWA PhD thesis, doi:10.26182/5d1ad35f77f01; Girard and
             Shragge (2020), Geophysical Prospecting 68(1):293-312,
             doi:10.1111/1365-2478.12794; Girard and Shragge (2020),
             Direct migration of ambient seismic data, Geophysical
             Prospecting 68(1):270-292, doi:10.1111/1365-2478.12792;
             Girard, Shragge and Olofsson (2023), Geophysics
             88(1):B21-B32, doi:10.1190/geo2021-0732.1; after Issa,
             Lumley and Pevzner (2017), GJI 209(3):1622-1628,
             doi:10.1093/gji/ggx109.
- consulted: 2026-09-14 (spec, cpu backend); 2026-09-15 (cuda
             backend, A7)
- by:        aaronjgirard
- what:      the correlation, deconvolution, rotation, and RMS
             convergence definitions of spec sect. 3 and 5, and the
             multi-gpu requirements of sect. 7, carried from the
             audit's survey of the tree.
- copied?:   no, per the audit's literature route: reimplemented
             from the spec. the inverse transform calls the core's
             vendored PocketFFT, compiled from the core checkout at
             the pin.

### tools/xcorr/ (the master batches), docs/specs/xcorr-v1.md sect. 7 addendum
- source:    the maintainer's design notes on the multi-GPU
             cross-correlation of the surviving variant,
             `~/xcorr_multigpu_notes.md` on the development
             workstation (a prose description of the
             parallelization strategy: masters partitioned across
             devices, per-device inner batches sized from free
             memory, one pass over the windows per batch, the
             result assembled by global master offset, the RMS
             partials reduced by host summation). the notes name
             CWP_CTEAM files as the reference implementation; none
             was opened.
- consulted: 2026-09-17
- by:        aaronjgirard
- what:      the batch axis and its sizing, the pass per batch, and
             the host-side assembly; the placing by row and the
             on-arrival involution fill are this repository's own.
- copied?:   no. strategy only, from prose; the code is written
             against the spec and the existing backends.

### benchmarks/xcorr_roofline.py, docs/roofline/ (reconstructed)
- source:    measurements of this repository's own stack kernel with
             NVIDIA Nsight Compute, on a Tesla V100-SXM2-32GB
             (Wendian g002) and a Quadro RTX 4000 (the development
             workstation); fixtures made with the core's spike,
             noise, and fft1.
- consulted: 2026-09-15
- by:        aaronjgirard
- what:      achieved dram throughput and arithmetic intensity per
             shape, the baselines and target of spec sect. 6.
- copied?:   no. numbers only; the raw Nsight Compute records sit
             beside the tables.

### docs/specs/xcorr-v1.md sect. 8 and sect. 11 item 4 (the ellipticity sharpening)
- source:    Haney, Mikesell, van Wijk and Nakahara (2012),
             Geophysical Journal International 191(1):189-206,
             doi:10.1111/j.1365-246X.2012.05597.x; Lin, Tsai and
             Schmandt (2014), Geophysical Journal International
             198(2):656-670, doi:10.1093/gji/ggu160; bibliographic
             data checked by web search against the publishers'
             pages. the formula as surveyed, from the core's audit
             ("Two capabilities outside the five"); the tree's
             claude/Mxcorr_ellipticity.cu was not opened.
- consulted: 2026-09-15
- by:        aaronjgirard
- what:      the papers are cited, not drawn on. the factor of one
             half, the pinned sign, the balanced two-sided result
             -i eta tan(kD), and the isotropic result
             -i eta J1(kD)/J0(kD) were derived from spec sect. 3 and
             checked numerically on a time-domain retrograde
             synthetic (a scratch script, not committed). Haney and
             others (2012) is where the mixed-component J1 result is
             published; Lin, Tsai and Schmandt (2014) is the
             published use of ellipticity from noise
             cross-correlations. the one-side remedy behind the
             side= ruling is ours, from the same derivation.
             neither paper's text was read for this entry.
- copied?:   no.

### tools/ellipticity/, tests/test_ellipticity.py
- source:    docs/specs/xcorr-v1.md sect. 8, as sharpened above; the
             core's vendored PocketFFT for the lag transforms of
             side=, compiled from the core checkout at the pin. no
             other source was consulted, and the tree's
             claude/Mxcorr_ellipticity.cu was not opened.
- consulted: 2026-09-15
- by:        aaronjgirard
- what:      the tool implements the spec's formula, water level,
             side= window, and refusals; the anchors build their
             retrograde synthetic from the definition of retrograde
             motion (at the crest the particle moves against the
             wave) and hold the tool to numpy's fft and a direct
             evaluation of the formula.
- copied?:   no. original work.

### tools/xcorr/ (norm=coherency), docs/specs/xcorr-v1.md sect. 3 and anchor A10
- source:    Prieto, Lawrence and Beroza (2009), Journal of Geophysical
             Research 114, B07303, doi:10.1029/2008JB006067; Bensen,
             Ritzwoller, Barmin, Levshin, Lin, Moschetti, Shapiro and
             Yang (2007), Geophysical Journal International
             169(3):1239-1260, doi:10.1111/j.1365-246X.2007.03374.x;
             bibliographic data checked by web search against the
             publishers' pages.
- consulted: 2026-09-23, 17:00 MDT
- by:        aaronjgirard
- what:      the cross-coherency estimator, the cross-spectrum of each
             window normalized by both amplitude spectra so the stack
             is phase alone, as the published formula states it;
             Bensen and others (2007) is cited as the spectral
             whitening the estimator applies per pair and window. the
             water level's reference (the root of the mean master
             powers' product), the sum convention, the norm=
             parameter with decon=y as its synonym, and the shortcut's
             standing under coherency are this repository's own, from
             spec sect. 3 and 4.
- copied?:   no. written from the formula, as the maintainer's brief
             states it from the papers, against the existing backends;
             neither paper's text was read for this entry, and the web
             search verified the bibliographic data only.

### docs/specs/hvsr-v1.md, tools/hvsr/, tests/test_hvsr.py, third_party/hvsr/ (reconstructed 2026-09-26, 08:30 MDT)
- source:    the maintainer's own repository hvsr_DRHO,
             github.com/aaronjgirard/hvsr_DRHO, opened in full:
             README.md, the doc/ page of the tool, Mhvsr.c,
             Mhvsr_gpu.c and Mhvsr_env.c, his own programs, which
             the core audit's rule 4 (ruled 2026-09-25) permits
             reading (docs/specs/hvsr-v1.md, opening paragraph); the
             core's docs/design/cwp-cteam-audit.md ("hvsr/", rows
             and findings) and ADR 0017 for CC-BY-4.0; the papers of
             hvsr-v1.md sect. 8: Thomson (1982), Proc. IEEE
             70(9):1055-1096; Nakamura (1989), QR RTRI 30(1):25-33;
             Konno and Ohmachi (1998), BSSA 88(1):228-241; O'Connell
             and Girard (2026), Seismica 5(2),
             doi:10.26443/seismica.v5i2.3013 (published 2026-09-10;
             cited as submitted until 2026-09-26, 11:09 MDT). the upstream,
             O'Connell (2026), HVSR code, Zenodo
             doi:10.5281/zenodo.19929263, CC-BY-4.0, was not
             fetched; it reached the port through hvsr_DRHO.
- consulted: 2026-09-16 (spec, cpu backend, cuda backend)
- by:        aaronjgirard
- what:      stage 1 of O'Connell's workflow as the port carries
             it: the Slepian tapers, the per-window multitaper ratio
             as a geometric mean over tapers, STA/LTA rejection, the
             log-mean over kept windows, Konno-Ohmachi smoothing,
             the combine modes and the log spread (hvsr-v1.md
             sect. 1), and the port's replacement of the CC-AR
             weighting. the one tool with two backends is this
             repository's own, against the port's twin programs.
- copied?:   no file is carried but the CC-BY-4.0 legal code
             (third_party/hvsr/LICENSE.txt, from LICENSE-docs). the
             code is written against the spec with the port read,
             which is why every tools/hvsr header takes the "derived
             from" form and the attribution. missing from this log
             since the port landed on 2026-09-16 (the 2026-09-25
             external review, sect. 5); written on 2026-09-26 from the
             spec, the manifest, the headers and the commit record,
             for the author to confirm or complete.

### tools/xcorr/, tools/ellipticity/, tools/hvsr/, tests/, docs/specs/ (the review fixes of 2026-09-26)
- source:    the core's docs/design/reviews/2026-09-25-external.md
             and 2026-09-26-internal.md, and its
             tests/reviews/2026-09-26/numerics/ (README.md and the
             scripts n03, n04, n05, n06, n09, n10, n12, f18, f19,
             f20), all the same project's work under Apache-2.0 and
             CC-BY-4.0; Allen (1978), BSSA 68(5):1521-1532,
             doi:10.1785/BSSA0680051521; Withers, Aster, Young,
             Beiriger, Harris, Moore and Trujillo (1998), BSSA
             88(1):95-106; Percival and Walden (1993), Spectral
             Analysis for Physical Applications, Cambridge University
             Press, sect. 7.1; Thomson (1982) and Konno and Ohmachi
             (1998) as above. bibliographic data for Allen (1978) and
             Withers and others (1998) checked by web search against
             the publisher's pages (GeoScienceWorld); Percival and
             Walden (1993) as the internal review cites it.
- consulted: 2026-09-26, 08:30 MDT
- by:        aaronjgirard, through an agentic session
- what:      the findings set the fixes (xcorr: the zero-power rule,
             coincident receivers, xcorr_nwin=, the maxlag= cap and
             its saturation, the circular lag axis, the transverse
             handedness; ellipticity: the coherency and o1
             refusals; hvsr: the STA/LTA sweep from the first full
             STA, non-finite windows, Konno-Ohmachi over the whole
             spectrum, the taper bounds, the lnstd centre, the
             combine prose, saturated conversions, the provenance
             headers). the papers are cited where the reviews cite
             them, for the STA/LTA sweep and the taper bound; their
             text was not read for these changes. F18's direct
             circular correlation is adapted into anchor A2, and the
             fixtures of n03, n05, n06 and n10 into H3, the taper
             refusals, H4 and the lnstd check.
- copied?:   no. the anchors re-express the review scripts'
             constructions in the suites' own style; no Madagascar
             source, selfdoc, wiki or binary was consulted, and no
             file under ~/CWP_CTEAM was opened.

## Phase 8

### examples/ (wa_dnr's check.py, ci.json and in-flow synthetic; hvsr_peak; xcorr_lag; the index), Makefile (exampleflows), .github/workflows/nightly.yml
- source:    no external source. In the tree and the core's:
             docs/specs/hvsr-v1.md sect. 1 items 4 and 5 (the
             STA/LTA sweep, and the Konno and Ohmachi (1998) window,
             which hvsr_peak/flow.py evaluates for its known curve);
             docs/specs/xcorr-v1.md sect. 3 (the lag convention
             xcorr_lag holds the tool to); tools/hvsr/tool.toml and
             tools/xcorr/tool.toml; the core's
             scripts/test_examples.py, examples/README.md and two of
             its examples, docs/adr/0021-gb-repro.md,
             docs/phase-8-handoff.md, the tool.toml files of the core
             tools the flows call, and
             docs/design/critic-review-2026-09-26.md sect. 6. The
             damped oscillator's amplitude response in hvsr_peak is
             the textbook single-degree-of-freedom form, written
             without consulting a source.
- consulted: 2026-09-26, from 09:25 MDT
- by:        aaronjgirard, through an agentic session
- what:      the known answers the check.py files hold the flows to
             (the smoothed H/V curve, the sign of a lag), the gate's
             five steps, and the wa_dnr map's state after batch 2.
- copied?:   no; no Madagascar source, selfdoc, wiki or binary was
             consulted, and no file under ~/CWP_CTEAM was opened.

### examples/hvsr_peak/README.md (the H/V above the analog curve, traced)
- source:    Thomson (1982) and Percival and Walden (1993), ch. 7, which
             tools/hvsr/tool.toml and docs/specs/hvsr-v1.md already
             cite, for the multitaper estimate as the spectrum seen
             through each taper's spectral window and for the
             tapers' concentrations; cited for that, not opened in
             this session. scipy.signal.windows.dpss (scipy 1.17.1,
             BSD-3-Clause), run in scratch as tapers independent of
             the tool's own, never copied into the tree.
- consulted: 2026-09-26, 15:00 MDT
- by:        aaronjgirard, through an agentic session
- what:      the expectation of hvsr's output from second moments,
             against which the README places the 2 to 3 percent;
             every number is the session's own computation.
- copied?:   no; no Madagascar source, selfdoc, wiki or binary was
             consulted, and no file under ~/CWP_CTEAM was opened.

### examples/wa_dnr/README.md (the reference curve above 6 Hz, traced)
- source:    no external source. In the tree and the core's:
             tools/pickpanel/tool.toml (the corridor walk and its
             noise-floor warning), tools/dispersion/tool.toml (the
             phase-shift sum of Park, Miller and Xia (1998), which
             it cites, recomputed with numpy in scratch) and
             tools/offgather/tool.toml; make_synthetic.py and ci.json
             here (the synthetic's band).
- consulted: 2026-09-26, 15:20 MDT
- by:        aaronjgirard, through an agentic session
- what:      why the reference leaves $c(f)$ above 6 Hz; every number
             is the session's own computation on the flow's outputs.
- copied?:   no; no Madagascar source, selfdoc, wiki or binary was
             consulted, and no file under ~/CWP_CTEAM was opened.

## The outside review of 2026-10-10

### tools/*/tool.toml (references), PROVENANCE.md, docs/specs/xcorr-v1.md sect. 10 (the citations, C2, C13, C14)
- source:    the Crossref records of doi:10.1111/1365-2478.12792,
             10.1111/1365-2478.12794, 10.1190/geo2021-0732.1,
             10.1093/gji/ggx109, 10.1029/2004GL019491,
             10.1029/2008JB006067, 10.1111/j.1365-246X.2007.03374.x,
             10.1111/j.1365-246X.2012.05597.x and 10.1093/gji/ggu160,
             and the DataCite record of doi:10.26182/5d1ad35f77f01,
             read through their public APIs; the review's finding C2
             (the "Girard (2020)" entry is Girard and Shragge (2020),
             Direct migration of ambient seismic data, 68(1):270-292).
- consulted: 2026-10-10, 16:00 MDT
- by:        aaronjgirard, through an agentic session
- what:      bibliographic data only: authors, year, title, journal,
             volume, pages and DOI of every entry the three tools
             cite, and of Shapiro and Campillo (2004), added to xcorr
             as the field's primary for the correlation of ambient
             noise. no paper's text was read.
- copied?:   no.

## Array beams (ADR 0068)

### docs/specs/array-beams-v1.md, tools/arraybeam/, tests/test_arraybeam.py
- source:    the core's docs/tools/beamsteer.md, tools/beamsteer/main.c
             (the core's own, Apache-2.0: the semblance normalisation
             for the identity of spec sect. 2.4) and ADR 0056; the
             core's ADR 0068; docs/design/prompt-2026-10-14-array-beams.md
             (the Kilauea use case); the Crossref records of
             doi:10.1109/PROC.1969.7278, 10.1029/2000RG000100,
             10.1121/1.380872, 10.1109/48.262292,
             10.1190/geo2011-0438.1, 10.1093/gji/ggu183 and
             10.1190/1.1439995, read through the public API for the
             bibliographic data; the published forms of the Bartlett
             and Capon estimators and the phase-only matched field,
             from training knowledge of those papers.
- consulted: 2026-10-15, 00:10 to 01:10 MDT
- by:        aaronjgirard, through an agentic session
- what:      the CSDM with pairwise live counts, the Bartlett beam
             (autos excluded, pair normalised), Capon with diagonal
             loading, the matched-field steering under c(f), local
             subarrays, the pair-distance limit, the peak row and
             its backazimuth under ADR 0056; the tests' numpy
             construction of the same. no file under ~/CWP_CTEAM
             was opened (the Mbeamsteer_* files included), and no
             Madagascar source, selfdoc, wiki or binary was
             consulted.
- copied?:   no. original work; the complex cholesky and the
             bin-recurrence of the steering phasors are textbook
             forms written out here.

## Frequency-Bessel panels (fjdisp)

### docs/specs/fjdisp-v1.md, tools/fjdisp/, tests/test_fjdisp.py, third_party/fjdisp/, examples/fjdisp_modes/
- source:    fjdisp v0.2.4 by Jeffrey Shragge, github.com/jshragge/fjdisp
             at commit d3e5e62 (2026-10-04), MIT (its LICENSE,
             copyright 2026 Jeffrey Shragge), from the maintainer's
             clone ~/fjdisp, read in full: src/fjdisp_core.c,
             src/Mfjdisp.cu, src/SConstruct, README.md, CHANGELOG.md,
             Makefile, link.sh, build_mac.sh (the maintainer's own
             build helper) and the tutorial's refs.bib (bibliographic
             data); the author's agreement to the port, relayed by the
             maintainer on 2026-11-16. For the parameters the Kilauea
             runs used, the maintainer's chains:
             Kilauea_ambient/fjdisp_kilauea/README.md and its
             SConstruct, REV2/c13_fjdisp/SUMMARY.md and run_c13.sbatch,
             and the method section of the part 2 paper. The Crossref
             records of doi:10.1029/2018JB016595,
             10.1046/j.1365-246X.2003.01929.x and 10.1190/1.1443845,
             read through the public API for the bibliographic data.
             The original binary as a black box: the Mac build of
             2026-10-05 and the Wendian build, run on synthetic data
             of our own for the parity of spec sect. 4.
- consulted: 2026-11-16, 20:06 MST to 20:38 MST
- by:        aaronjgirard, through an agentic session
- what:      the operator, the unit-column adjoint, the damped and
             group-sparse Cauchy solves in model and data space with
             their weights, stopping rule and diagnostics, the lag
             placement, the alias and aperture limits, the steering
             products and the normalisations, as spec sect. 2 states
             them; the parameter names and defaults.
- copied?:   translated, not copied: tools/fjdisp follows the two
             upstream sources in structure and arithmetic, under the
             "derived from" form and the MIT notice in every header
             (the core's ADR 0043). The upstream's calls into the
             madagascar api, blas and lapack are replaced by the core's
             libgb, gbcli and pocketfft and by loops written here;
             the cuda backend's gram kernels are our own. No
             madagascar file (library, header, build framework,
             selfdoc, wiki) was opened, and no file under ~/CWP_CTEAM.
             The upstream LICENSE is carried byte for byte as
             third_party/fjdisp/LICENSE.txt. Flagged for the
             maintainer and the author before merge: the GPL-2.0
             notice and the Colorado School of Mines copyright line
             still in the upstream's source headers (spec sect. 6
             item 1, the manifest).

## The outside review of 2026-10-15

### every tool, one line each

Added 2026-10-20 13:32 MDT, after the core's list of the same name (the core's
`PROVENANCE.md`; its review of 2026-10-15, N9). Each line quotes the
tool's own header, its `Provenance:` claim and its `Algorithm:` line
word for word, and names the references its tool.toml cites by
first author and year, so the list states what the tree records and
no more; the full citations are in the tool.toml, which the manual
prints. Two papers with one first author and year take a and b in
their tool.toml's order: Girard and Shragge (2020a) is the paper on
automated processing, (2020b) the one on direct migration. The
core's `scripts/check_citations.py --root .` holds header, tool.toml
and this list to each other in ci.

- `tools/arraybeam/`: its header reads `Provenance: original work` and `Algorithm: Bartlett beam after Lacoss, Kelly and Toksoz (1969), Geophysics 34:21-38, and Rost and Thomas (2002), Rev. Geophys. 40:1008; Capon (1969), Proc. IEEE 57:1408-1418; matched field after Bucker (1976), JASA 59:368-373, and Corciulo and others (2012), Geophysics 77:KS33-KS41; slowness convention of the core's ADR 0056; docs/specs/array-beams-v1.md.`; its tool.toml cites Lacoss et al. (1969); Capon (1969); Rost and Thomas (2002); Bucker (1976); Baggeroer et al. (1993); Corciulo et al. (2012); Gal et al. (2014); Cole (1995).
- `tools/ellipticity/`: its header reads `Provenance: original work` and `Algorithm: Girard (2019), UWA PhD thesis, doi:10.26182/5d1ad35f77f01; Girard and Shragge (2020), Geophysical Prospecting 68(1):293-312, doi:10.1111/1365-2478.12794; Girard and Shragge (2020), Direct migration of ambient seismic data, Geophysical Prospecting 68(1):270-292, doi:10.1111/1365-2478.12792; Girard, Shragge and Olofsson (2023), Geophysics 88(1):B21-B32, doi:10.1190/geo2021-0732.1; after Issa, Lumley and Pevzner (2017), GJI 209:1622.`; its tool.toml cites Girard (2019); Girard and Shragge (2020a); Girard and Shragge (2020b); Girard et al. (2023); Issa et al. (2017); Haney et al. (2012); Lin et al. (2014).
- `tools/fjdisp/`: its header reads `Provenance: derived from fjdisp (Jeffrey Shragge), MIT, see third_party/fjdisp/MANIFEST.toml` and `Algorithm: frequency-Bessel transform after Wang, Wu and Chen (2019), JGR Solid Earth 124(4):3708-3723, and Forbriger (2003), GJI 153(3):719-734; Cauchy-sparse IRLS after Sacchi and Ulrych (1995), Geophysics 60(4):1169-1177; translated from Shragge (2026), fjdisp v0.2.4, unpublished; docs/specs/fjdisp-v1.md.`; its tool.toml cites Wang et al. (2019); Forbriger (2003); Sacchi and Ulrych (1995); Shragge (2026).
- `tools/hvsr/`: its header reads `Provenance: derived from O'Connell (2026) through the maintainer's hvsr_DRHO, CC-BY-4.0, see third_party/hvsr/MANIFEST.toml` and `Algorithm: Thomson (1982), Proc. IEEE 70(9):1055-1096; Percival and Walden (1993), sect. 7.1; Nakamura (1989), QR RTRI 30(1):25-33; Allen (1978), BSSA 68(5):1521-1532; Withers and others (1998), BSSA 88(1):95-106; Konno and Ohmachi (1998), BSSA 88(1):228-241; O'Connell and Girard (2026), Seismica 5(2), doi:10.26443/seismica.v5i2.3013. Read in full, the maintainer's own programs (core audit rule 4, 2026-09-25; docs/specs/hvsr-v1.md): Mhvsr.c, Mhvsr_gpu.c and Mhvsr_env.c of hvsr_DRHO, github.com/aaronjgirard/hvsr_DRHO, with its README and the tool page beside it.`; its tool.toml cites Thomson (1982); Nakamura (1989); Allen (1978); Withers et al. (1998); Percival and Walden (1993); Konno and Ohmachi (1998); O'Connell (2026); O'Connell and Girard (2026).
- `tools/xcorr/`: its header reads `Provenance: original work` and `Algorithm: Girard (2019), UWA PhD thesis, doi:10.26182/5d1ad35f77f01; Girard and Shragge (2020), Geophysical Prospecting 68(1):293-312, doi:10.1111/1365-2478.12794; Girard and Shragge (2020), Direct migration of ambient seismic data, Geophysical Prospecting 68(1):270-292, doi:10.1111/1365-2478.12792; Girard, Shragge and Olofsson (2023), Geophysics 88(1):B21-B32, doi:10.1190/geo2021-0732.1; after Issa, Lumley and Pevzner (2017), GJI 209:1622.`; its tool.toml cites Shapiro and Campillo (2004); Girard (2019); Girard and Shragge (2020a); Girard and Shragge (2020b); Girard et al. (2023); Issa et al. (2017); Prieto et al. (2009); Bensen et al. (2007).
