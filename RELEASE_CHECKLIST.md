# Release checklist

The package is built and tested but not published. Each step below needs your account or your decision.

1. Merge `sprint/prevalence-toolkit` into `main` (after `sprint/paper-caretaker`, which carries the audit code).
2. Create a PyPI account at pypi.org, turn on two-factor sign-in, and create an API token scoped to the new project. The name `nogold-prevalence` was free on Dec 4, 2026; check it again before you upload.
3. Build and check: `py -3.13 -m pip install build twine`, then `py -3.13 -m build` and `py -3.13 -m twine check dist/*`.
4. Try it on TestPyPI first: `py -3.13 -m twine upload --repository testpypi dist/*`, then install it in a clean virtual environment and run `nogold-audit-estimate --help`.
5. Upload to PyPI: `py -3.13 -m twine upload dist/*`.
6. Tag the release: `git tag v0.1.0` and `git push origin v0.1.0`.
7. Zenodo: sign in at zenodo.org with GitHub, switch on this repository under GitHub settings, then publish a GitHub release for the tag. Zenodo mints the DOI.
8. Put the DOI and the arXiv identifier into `CITATION.cff` (`doi:` and the preferred citation), update `date-released` to the real date, commit, and tag a patch release if the file changed after the tag.
9. Add the repository link to the paper once the DOI exists.
