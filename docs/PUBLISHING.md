# Public-release preparation

This directory is self-contained. Upload its contents to the intended GitHub repository; do not upload the entire research workspace. The sibling ZIP is the corresponding source archive, and its SHA-256 is in the sibling `SHA256SUMS.txt`.

The repository is https://github.com/firewen/grtm-dfa (SSH: `git@github.com:firewen/grtm-dfa.git`), currently private. Before assigning a public release tag, complete author-maintained citation metadata. The manuscript filename and SHA-256 are recorded, but an author list, final article title and DOI must come from the authors. A private repository must not be described as a publicly available archive in the manuscript.

The root LICENSE is copied unchanged from the existing project. This package contains the project's source, portable wrappers, synthetic models and selected computed reference values. External comparison software and waveforms are not bundled.

Recommended publication contents are all files listed by `MANIFEST.json` plus that manifest itself. `.gitignore` excludes build products and run directories. Keep this release snapshot's manifest intact; if files are subsequently edited, regenerate the manifest when preparing a new snapshot.

The manuscript currently says that a citable archive has not been released. After actual publication, update its software-availability statement using the real repository URL, release tag and archive identifier. The local package date does not establish a public release date.
