# Reporting a security vulnerability

Keep suspected vulnerabilities, sensitive archives and filenames out of
public issues and pull requests. Use **Report a vulnerability** under the
repository's **Security** → **Advisories** tab. If the option is unavailable,
request a private contact without disclosing the issue.

Include the affected Fulgur version, operating system, CLI command or SDK
calls, and the observed impact. Use the smallest input you can safely share.
If an archive contains confidential data, describe the failure and share a
sanitized reproducer when possible.

## Integrity and authenticity

Record checksums and the optional FGIC stream digest detect accidental
damage. Anyone who changes the data can recompute them. A successful
`fulgur --test` does not authenticate the sender or establish that the
contents are safe. Verify provenance separately before trusting an archive
or executing a self-extracting file.

For other bugs, see the [contributing guide](CONTRIBUTING.md).
