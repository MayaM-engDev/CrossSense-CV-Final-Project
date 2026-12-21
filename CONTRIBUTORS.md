# Contributors

CSE 429: Computer Vision and Pattern Recognition, Fall 2026, Egypt-Japan University of Science and Technology.

Every member adds or corrects their own row. Order and names here are the identity block used in the report, poster, slides and video.

| Member | Name | GitHub | Branches | Ported (official code) | Own code | Results | PRs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Seif Osama Fayed | [seiffayed](https://github.com/seiffayed) | seif/repo-setup, seif/cupl-reproduce | features/extract.py | repo setup, reproduce_cupl.py, docs/proposal.pdf | results/cupl_official.csv (E2) | #7, #8 |
| 2 | Maya Maged Hanafi Mohamed | [MayaM-engDev](https://github.com/MayaM-engDev) | feat2/port-baseline-metrics, feat2/eval-metrics-and-random | models/baseline.py | eval/metrics.py | results/random.csv, results/zeroshot.csv, results/final_table.md | #10, #11, #24, #25 |
| 3 | Maram Elsayed Mohamed | [marammazroa7](https://github.com/marammazroa7) | maram/cache-model, maram/qualitative-analysis | models/cache.py | qualitative.py, tests/test_cache.py | results/qualitative/ (E5) | #13, #14 |
| 4 | Ahmed Osama Ahmed | [basiouny54](https://github.com/basiouny54) | feat4/tip-adapter, feat4/sweep | models/tip_adapter.py | sweep.py | results/tip_adapter.csv (E1), results/sweep/sweep.csv (E4) | #12, #17, #21 |
| 5 (lead) | Hala Ali Mostafa Atef Elarishy | [halaelarishyy](https://github.com/halaelarishyy) | lead/run-py, lead/cupl-prompts, lead/docs, lead/run-csv-fix | run.py | models/cupl_prompts.py, README.md, CONTRIBUTORS.md | results/cupl.csv (E3, CuPL rows) | #18, #19, #20, #22 |
| 6 | Menna Allah Ehab | [MennaElfky](https://github.com/MennaElfky) | member6/ported-code, member6/run-official | models/tip_adapter_f.py, models/cupl.py | scripts/run_official.sh | results/official/ (10 logs), results/tip_adapter_f.csv | #15, #16 |

## Credits

Official code is used from two repositories, pinned as submodules in `third_party/` and never edited:

- Tip-Adapter, Zhang et al., ECCV 2022: https://github.com/gaopengcuhk/Tip-Adapter (commit d0e2d6f)
- CuPL, Pratt et al., ICCV 2023: https://github.com/sarahpratt/CuPL (commit 719619c)

Neither repository ships a license file. Every file with copied code starts with a header naming its source file, function, commit and our changes.
