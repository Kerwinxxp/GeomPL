# Scope and evidence audit

Date: 2026-09-05. Question: recent top-conference image geolocation privacy defenses, preferring DP/mDP; inform GeoBayes design. Assumption: 2023-2025 complete years plus verified 2026 work; old/journal/workshop/preprint separated. Primary sources: official proceedings, full author manuscripts, public code; secondary sources discovery only.

Planning tool discovery found no callable update_plan in ALL_TOOLS. Plan tracked here: discovery complete; follow-up and gap reconciliation complete; synthesis complete; artifact verification complete. Two bounded research lanes were delegated under the Deep Research skill: direct non-DP defenses and image DP mechanisms. Parent verified consequential sources and owns synthesis.

Artifact QA: all seven rendered pages visually inspected. Shortened the first-page title to eliminate an orphan final character, rebuilt, and rechecked that page. Final PDF has seven nonempty text pages and 34 clickable link annotations; no observed clipping or overlap.

Query families executed: image geolocation privacy defense 2023/2024/2025/2026; geolocation privacy differential privacy; image geo-indistinguishability; image privacy metric differential privacy with year constraints; venue-restricted searches for CVPR/ICCV/ECCV/USENIX/CCS/NDSS/PETS; exact-title follow-ups for GeoShield, VPR-Cloak, Doxing, Granular Privacy Control, Contextual Integrity, LDP-Slicing, FedXDS, LDP-Feat, PI-Net. SoK local PDF read and official publication found.

Gap matrix:
- Direct defenses: GeoShield AAAI2026 and VPR-Cloak ICCV2025 official venues + full methods confirmed. Neither gives DP. Closed-source results are historical model-specific empirical observations.
- Location DP intersection: none satisfying all four criteria verified; absence not proved. Avoid first-ever claims.
- Output granularity: Granular EMNLP2024 is message flagging, Contextual Integrity ICLR2026 benchmark. No image release.
- Doxing final venue: ICLR official2026 page verified, old arXiv/workshop variants not conflated. Appendix J adversarial experiment n=5, Gaussian is not calibrated DP.
- MissionImpossible PoPETs2025 DP: appendix H discussion only. No implemented release proof.
- LDP-Feat: ICCV2023 paper + author supplementary read. Descriptor LDP, localization preserved.
- Posthoc: NeurIPS2023 main page + full PDF read. Local input-neighborhood reconstruction privacy, no geographical distance.
- FedXDS: official ICCV2025 PDF independently downloaded/read in memory, matches fixed-mask proof caveat; arXiv2026 deposit not publication year. Do not transplant guarantee.
- LDP-Slicing: CVF2026 search index and official full PDF read, per-pixel grain and loose full-image composition confirmed. No location evaluation.
- Masked DP: official ECCV2024 workshop poster agenda verified, not main. Training gradient mechanism.
- CODER: SoK citation and secondary bibliographic lead only, primary full text unavailable. No equation claims.
- Building privacy journal: author site/repo lead, primary final paper not fully read. No quantitative claims.
- GeoSTA: primary arXiv only, no venue confirmed.

Key parent-visible web provenance references: turn55search0 VPR official; turn82view0/turn84view1 GeoShield final; turn46view0 Granular; turn73view0 MissionImpossible; turn51search0/turn53view1 Doxing; turn51search1/turn46view2 Contextual; turn82view1 LDPFeat; turn83view0/1 Posthoc; turn75search12/turn79view1 FedXDS; turn64search0/turn60view1 LDPSlicing; turn81view1/2 MaskDP; turn80search0 PINet; turn36search0 SoK. Native references retained here only, not in delivered PDF.

Stopping rationale: exact-title/venue/full-method checks now support material sections; repeated discovery mostly returned duplicates or coordinate/training privacy. Remaining full-text gaps are explicitly excluded from core conclusions. This is targeted deep research, not a census of every proceedings paper. No experimental reproduction performed this turn.
