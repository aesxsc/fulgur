# Reporting a security vulnerability

Keep suspected vulnerabilities, sensitive archives, and private filenames out
of public issues and pull requests.

Use **Report a vulnerability** under the repository's **Security → Advisories**
tab on GitHub. Include the affected Fulgur version, operating system, CLI
command or SDK calls, observed impact, and the smallest reproducer you can
safely share. We aim to acknowledge reports within 7 days.

## Supported versions

Security fixes are provided for the latest `0.1.x` release on `main`.

## Integrity and authenticity

Per-record Adler-32 checksums and the default `FGIC` whole-stream XXH3-128
digest detect accidental damage. Anyone who modifies the data can recompute
them — a passing `fulgur --test` does not authenticate the sender or prove
that archive contents are safe. Verify provenance separately before trusting
an archive or running a self-extracting bundle.

For ordinary bugs, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
