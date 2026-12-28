# fish completion for fulgur

function __fulgur_is_bench
    set -l cmd (commandline -opc)
    test (count $cmd) -ge 2
    and contains -- $cmd[2] bench -b --benchmark
end

function __fulgur_is_gpu
    set -l cmd (commandline -opc)
    test (count $cmd) -ge 2
    and contains -- $cmd[2] gpu daemon
end

function __fulgur_not_bench
    not __fulgur_is_bench
    and not __fulgur_is_gpu
end

function __fulgur_archive_files
    set -l token (commandline -ct)
    __fish_complete_suffix "$token" .fg
    __fish_complete_suffix "$token" .tar.fg
end

function __fulgur_needs_archive
    __fulgur_not_bench
    and __fish_seen_argument -s d -l decompress -s t -l test -l info -s x -l extract -l list
end

set -l __fulgur_presets 'fast high extreme lz'
set -l __fulgur_backends 'auto cpu cuda'
set -l __fulgur_devices '0 1 2 3'

# Subcommands
complete -c fulgur -n '__fish_is_first_arg' -a bench -d 'Run built-in codec benchmark'
complete -c fulgur -n '__fish_is_first_arg' -a gpu -d 'Inspect, stop or warm the GPU session'

# Main options
complete -c fulgur -n __fulgur_not_bench -s d -l decompress -d 'Restore compressed input'
complete -c fulgur -n __fulgur_not_bench -s t -l test -d 'Verify compressed input without writing output'
complete -c fulgur -n __fulgur_not_bench -l info -d 'Inspect framing, inner version and size; verify FGIC'
complete -c fulgur -n __fulgur_not_bench -s a -l archive -d 'Pack files and directories into one archive'
complete -c fulgur -n __fulgur_not_bench -s x -l extract -d 'Extract an archive into a new directory'
complete -c fulgur -n __fulgur_not_bench -l list -d 'List archive members and verify the stream'
complete -c fulgur -n __fulgur_not_bench -l strip-components -x -a '0 1 2 3' -d 'Strip leading path components'
complete -c fulgur -n __fulgur_not_bench -s O -l to-stdout -d 'Extract selected regular members to stdout'
complete -c fulgur -n __fulgur_not_bench -l symlinks -d 'Store or restore safe relative intra-archive symlinks'
complete -c fulgur -n __fulgur_not_bench -s L -l dereference -d 'Follow symlinks when creating an archive'
complete -c fulgur -n __fulgur_not_bench -s c -l stdout -d 'Write binary output to stdout'
complete -c fulgur -n __fulgur_not_bench -s o -l output -r -F -d 'Set output path (- for stdout)'
complete -c fulgur -n __fulgur_not_bench -l output-dir-flat -x -a '(__fish_complete_directories)' -d 'Write individual outputs into an existing directory'
complete -c fulgur -n __fulgur_not_bench -s f -l force -d 'Replace an existing output file'
complete -c fulgur -n __fulgur_not_bench -s k -l keep -d 'Keep source files'
complete -c fulgur -n __fulgur_not_bench -l sfx -d 'Create a self-extracting executable'
complete -c fulgur -n __fulgur_not_bench -l sfx-stub -r -F -d 'Select a trusted Fulgur stub'
complete -c fulgur -n __fulgur_not_bench -l verify -d 'Read back compressed output before publication'
complete -c fulgur -n __fulgur_not_bench -l sync -d 'Flush output file and parent directory to disk'
complete -c fulgur -n __fulgur_not_bench -l color -x -a 'auto always never' -d 'Select terminal colors'
complete -c fulgur -n __fulgur_not_bench -l progress -x -a 'auto always never' -d 'Control progress reporting'
complete -c fulgur -n __fulgur_not_bench -l rm -d 'Sync and publish output before removing source'
complete -c fulgur -n __fulgur_not_bench -s r -l recursive -d 'Process regular files inside directories individually'
complete -c fulgur -n __fulgur_not_bench -l include -x -d 'Include only matching paths'
complete -c fulgur -n __fulgur_not_bench -l exclude -x -d 'Exclude only matching paths'
complete -c fulgur -n __fulgur_not_bench -s l -l level -l preset -x -a "$__fulgur_presets" -d 'Compression preset'
complete -c fulgur -n __fulgur_not_bench -l backend -x -a "$__fulgur_backends" -d 'Select encoder backend'
complete -c fulgur -n __fulgur_not_bench -l device -x -a "$__fulgur_devices" -d 'Require CUDA on selected device'
complete -c fulgur -n __fulgur_not_bench -s T -l threads -x -a '0 1 2 4 8 16 32' -d 'Cap CPU worker threads (0 = auto)'
complete -c fulgur -n __fulgur_not_bench -l memlimit -x -a '0 256M 512M 1G 2G 4G 8G' -d 'Cap decode RAM budget'
complete -c fulgur -n __fulgur_not_bench -l vram-limit -x -a '0 512M 1G 2G 4G 8G' -d 'Cap CUDA workspace budget'
complete -c fulgur -n __fulgur_not_bench -l gpu-session -d 'Use or start the per-user GPU session'
complete -c fulgur -n __fulgur_not_bench -l no-gpu-session -d 'Run CUDA in-process without the GPU session'
complete -c fulgur -n __fulgur_not_bench -l daemon -d 'Alias for --gpu-session'
complete -c fulgur -n __fulgur_not_bench -l no-daemon -d 'Alias for --no-gpu-session'
complete -c fulgur -n __fulgur_not_bench -l stream-checksum -d 'Verify record order with whole-stream checksum'
complete -c fulgur -n __fulgur_not_bench -l no-stream-checksum -d 'Write without whole-stream checksum'
complete -c fulgur -n __fulgur_not_bench -l json -d 'Emit JSON summary'
complete -c fulgur -n __fulgur_not_bench -l jsonl -d 'Emit one JSON object per line'
complete -c fulgur -n __fulgur_not_bench -s q -l quiet -d 'Suppress verbose and progress reporting'
complete -c fulgur -n __fulgur_not_bench -s v -l verbose -d 'Show backend, sizes, speed, time and ratio'
complete -c fulgur -n __fulgur_not_bench -s h -l help -d 'Show help'
complete -c fulgur -n __fulgur_not_bench -s V -l version -d 'Show build version'
complete -c fulgur -n __fulgur_not_bench -s b -l benchmark -d 'Run built-in benchmark'

# Archive prioritization when decompressing, inspecting, testing, listing, or extracting
complete -c fulgur -n __fulgur_needs_archive -a '(__fulgur_archive_files)'

# Bench subcommand options
complete -c fulgur -n __fulgur_is_bench -s l -l level -l preset -x -a "$__fulgur_presets" -d 'Compression preset'
complete -c fulgur -n __fulgur_is_bench -l backend -x -a "$__fulgur_backends" -d 'Select encoder backend'
complete -c fulgur -n __fulgur_is_bench -l device -x -a "$__fulgur_devices" -d 'Select CUDA device index'
complete -c fulgur -n __fulgur_is_bench -l compare -x -a 'zstd lz4 xz gzip all' -d 'Compare CLI codecs'
complete -c fulgur -n __fulgur_is_bench -l cold -d 'Force fresh CUDA init per CLI run'
complete -c fulgur -n __fulgur_is_bench -l warm -d 'Pre-warm the GPU session before CLI runs'
complete -c fulgur -n __fulgur_is_bench -l quick -d 'Run one CLI pass'
complete -c fulgur -n __fulgur_is_bench -l runs -x -d 'Run 1 to 100 CLI passes'
complete -c fulgur -n __fulgur_is_bench -l duration -x -a '5 10 22 60 90 180' -d 'Target benchmark duration in seconds'
complete -c fulgur -n __fulgur_is_bench -l full -d 'Run extensive shareable suite across 6 workloads (~1-2 min)'
complete -c fulgur -n __fulgur_is_bench -l extended -d 'Run larger workload including extreme'
complete -c fulgur -n __fulgur_is_bench -l save -r -F -d 'Save machine-readable JSON report to file'
complete -c fulgur -n __fulgur_is_bench -l no-compare -d 'Skip auto-detected peer tool checks in --full'
complete -c fulgur -n __fulgur_is_bench -l compare-reports -r -F -d 'Compare two saved JSON reports side-by-side'
complete -c fulgur -n __fulgur_is_bench -l diff -r -F -d 'Alias for --compare-reports'
complete -c fulgur -n __fulgur_is_bench -l color -x -a 'auto always never' -d 'Select terminal colors'
complete -c fulgur -n __fulgur_is_bench -s q -l quiet -d 'Suppress progress and non-error notes'
complete -c fulgur -n __fulgur_is_bench -s v -l verbose -d 'Show per-workload sizes and rates'
complete -c fulgur -n __fulgur_is_bench -l json -d 'Write versioned JSON to stdout'
complete -c fulgur -n __fulgur_is_bench -s h -l help -d 'Show benchmark help'

# GPU session subcommand
complete -c fulgur -n '__fulgur_is_gpu; and test (count (commandline -opc)) -eq 2' -a 'status stop warm' -d 'GPU session action'
complete -c fulgur -n __fulgur_is_gpu -l device -x -a "$__fulgur_devices" -d 'Select CUDA device index'
complete -c fulgur -n __fulgur_is_gpu -l idle -x -a '30 60 120 300' -d 'Idle exit timeout in seconds'
complete -c fulgur -n __fulgur_is_gpu -l trim -x -a '15 30 60' -d 'Idle workspace trim timeout in seconds'
complete -c fulgur -n __fulgur_is_gpu -s h -l help -d 'Show GPU session help'
