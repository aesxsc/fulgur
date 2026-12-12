# Fulgur command-line guide

Run `fulgur --version` to check the installed version and `fulgur --help` for
the available options. If the executable is outside your PATH, use its full
path.

## Files and directories

```text
fulgur report.bin
fulgur --test report.bin.fg
fulgur -d -o report.restored report.bin.fg
fulgur -a -o project.tar.fg project
fulgur --list project.tar.fg
fulgur --test project.tar.fg
fulgur -x -o restored project.tar.fg
```

Compression leaves source files in place. Pass multiple files to compress each
to its own `.fg` file in one process. Use `-a` with `-o` to bundle multiple paths
in one archive. Directory extraction requires a new destination and keeps the
archived names. In the example, the original files appear under
`restored/project`. Replacing an existing output file requires `--force`.

`--test` decodes the stream, checks record checksums and verifies the stream
ending without writing an output file. Builds with archive support also check
the directory archive structure and member paths. Removing or reordering intact
records can still leave a valid stream. For byte-for-byte archive verification,
save a SHA-256 checksum when you create the archive and compare it after storage
or transfer. On Linux, use `sha256sum report.bin.fg > report.bin.fg.sha256` to
save the checksum and `sha256sum -c report.bin.fg.sha256` to check it.

## Streams and scripts

```text
fulgur -c report.bin > report.bin.fg
fulgur --test - < report.bin.fg
fulgur -d -c report.bin.fg > report.restored
```

Use `-` as the input path to read from standard input. Use `-c` or `-o -` for
binary output on standard output. Diagnostics go to standard error. Check the
exit status before using output from an operation. A failed stream can leave
partial data in a pipe or shell redirection. A failed or interrupted archive
listing can also leave partial output. For a staged file output, give
Fulgur the destination path using `-o`. Choose a separate output path when
reading from a file, including when the shell redirects that file to standard
input.

Use `-x` to extract a directory archive from standard input or a named pipe.
When restoring with `-d` to a named destination, Fulgur detects directory
archives automatically from regular input files.

On Windows, use Command Prompt for shell input redirection. PowerShell 7.4
or later supports binary stdout redirection and pipes between native
programs. In older PowerShell versions, use `-o` for file output.
[PowerShell redirection reference](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_redirection)

Exit status is 0 on success, 1 when an operation fails, and 2 for invalid
arguments. A handled interrupt returns 130. A handled SIGTERM on Linux returns
143. Use `--` before filenames that start with a dash.

## Compression choices

`fast` is the default preset. Select `balanced`, `high` or `max-ratio` with
`-l` to trade speed and memory for compression. Use `-v` to see which backend
handled a compression job and how many bytes were processed.

With `--backend auto`, small jobs can use software to avoid CUDA startup.
Eligible regular-file operations can retry on the CPU after a GPU failure.
Use `--backend cuda` to require accelerated encoding or `--backend cpu` to
select software explicitly. Decoding runs on the CPU for both archive types.

See the [format guide](format.md) for stream and directory archive details.
