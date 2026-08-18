# Phase 1 submission checklist

- [x] Add team names Lakshya and Ekansh to the title slide and documentation.
- [ ] Add college, study year, contact number, and final repository URL.
- [ ] Train and evaluate on the official organizer-provided KLA data.
- [ ] Add official PSNR, SSIM, LPIPS, device, pair count, and runtime to results.
- [ ] Confirm the repository link is public/accessible as required by the portal.
- [x] Include the 306 KB procedural checkpoint for reproducible inference.
- [ ] Replace it with the final official-data checkpoint before submission.
- [x] Run `pytest -q` and dataset validation in a clean dependency environment.
- [x] Run the exact inference command from a clean environment.
- [x] Check same-name float32 `.npy` outputs, shapes, and finite `[0,1]` values.
- [x] Review every slide and export the final PDF.
- [x] Scan intended Git files for data, credentials, personal paths, and unwanted outputs.
- [ ] Submit early enough to re-open every uploaded file and link.

## Requirement audit

| KLA requirement | Current status |
|---|---|
| Semiconductor problem context | Covered in README, docs, and presentation |
| Speckle + Gaussian noise + downsampling | Covered in data contract and procedural generator |
| Restored evaluator output | Verified same-name float32 2x `.npy`, finite and `[0,1]` |
| Dataset structure/dimensions | Strictly validated; official arrays still need placement |
| AI/deep-learning approaches | Architecture and reference alternatives documented |
| PSNR, SSIM, LPIPS | Freshly reproduced on six procedural test pairs |
| Runtime/performance | CPU model and end-to-end measured; H100/batching pending |
| Knowledge-session clarifications | Range handling, no evaluator normalization, hidden-test hygiene covered |
| Phase 1 deliverables | Package exists; GitHub URL, official checkpoint/results, and team contact fields pending |
