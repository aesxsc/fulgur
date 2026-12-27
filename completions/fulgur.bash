# bash completion for fulgur                                -*- shell-script -*-

_fulgur_complete() {
    local cur prev words cword split=false eq_prefix=""
    if declare -F _init_completion >/dev/null 2>&1; then
        _init_completion -s -n := || return
    else
        cur=${COMP_WORDS[COMP_CWORD]}
        prev=${COMP_WORDS[COMP_CWORD-1]}
        words=("${COMP_WORDS[@]}")
        cword=$COMP_CWORD
        if [[ $prev == = && cword -ge 2 ]]; then
            prev=${words[cword-2]}
            split=true
        elif [[ $cur == --*=* ]]; then
            prev=${cur%%=*}
            eq_prefix="${prev}="
            cur=${cur#*=}
            split=true
        fi
    fi

    local presets="fast high extreme lz"
    local backends="auto cpu cuda"
    local devices="0 1 2 3"
    local bench_opts="-l --level --preset --backend --device --full --no-compare --duration --save --compare-reports --diff --compare --cold --warm --quick --runs --extended -q --quiet -v --verbose --color --json -h --help"
    local gpu_cmds="status stop warm"
    local gpu_opts="--device --idle --trim -h --help"
    local main_opts="
        -d --decompress -t --test --info
        -a --archive -x --extract --list --strip-components -O --to-stdout --symlinks -L --dereference
        -c --stdout -o --output --output-dir-flat -f --force -k --keep --rm --verify --sync --sfx --sfx-stub --color --progress -r --recursive --include --exclude
        -l --level --preset --backend --device -T --threads --memlimit --vram-limit --gpu-session --no-gpu-session --daemon --no-daemon --stream-checksum --no-stream-checksum
        --json --jsonl -q --quiet -v --verbose -h --help -V --version
        -b --benchmark bench gpu daemon
    "

    local i is_bench=false is_gpu=false end_opts=false archive_input=false
    if (( cword >= 2 )); then
        case ${words[1]} in
            bench|-b|--benchmark) is_bench=true ;;
            gpu|daemon) is_gpu=true ;;
        esac
    fi
    for (( i = 1; i < cword; ++i )); do
        case ${words[i]} in
            --) end_opts=true; break ;;
            -d|--decompress|-t|--test|--info|-x|--extract|--list) archive_input=true ;;
        esac
    done

    if $is_gpu; then
        case $prev in
            --device)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "$devices" -- "$cur"))
                return
                ;;
            -T|--threads)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "0 1 2 4 8 16 32" -- "$cur"))
                return
                ;;
            --memlimit|--vram-limit)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "0 256M 512M 1G 2G 4G 8G" -- "$cur"))
                return
                ;;
            --idle|--trim)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "15 30 60 120 300" -- "$cur"))
                return
                ;;
        esac
        if $split; then
            return
        fi
        if (( cword == 2 )) && [[ $cur != -* ]]; then
            COMPREPLY=($(compgen -W "$gpu_cmds" -- "$cur"))
            return
        fi
        COMPREPLY=($(compgen -W "$gpu_opts" -- "$cur"))
        return
    fi

    if $is_bench; then
        case $prev in
            -l|--level|--preset)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "$presets" -- "$cur"))
                return
                ;;
            --backend)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "$backends" -- "$cur"))
                return
                ;;
            --device)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "$devices" -- "$cur"))
                return
                ;;
            -T|--threads)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "0 1 2 4 8 16 32" -- "$cur"))
                return
                ;;
            --memlimit|--vram-limit)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "0 256M 512M 1G 2G 4G 8G" -- "$cur"))
                return
                ;;
            --compare)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "zstd lz4 xz all" -- "$cur"))
                return
                ;;
            --runs)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "1 3 5 10" -- "$cur"))
                return
                ;;
            --duration)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "5 10 22 60 90 180" -- "$cur"))
                return
                ;;
            --save|--compare-reports|--diff)
                COMPREPLY=($(compgen -f -- "$cur"))
                return
                ;;
        esac
        if $split; then
            return
        fi
        COMPREPLY=($(compgen -W "$bench_opts" -- "$cur"))
        return
    fi

    if ! $end_opts; then
        case $prev in
            -l|--level|--preset)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "$presets" -- "$cur"))
                return
                ;;
            --color|--progress)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "auto always never" -- "$cur"))
                return
                ;;
            --backend)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "$backends" -- "$cur"))
                return
                ;;
            --device)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "$devices" -- "$cur"))
                return
                ;;
            -T|--threads)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "0 1 2 4 8 16 32" -- "$cur"))
                return
                ;;
            --memlimit|--vram-limit)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "0 256M 512M 1G 2G 4G 8G" -- "$cur"))
                return
                ;;
            --strip-components)
                COMPREPLY=($(compgen -P "$eq_prefix" -W "0 1 2 3" -- "$cur"))
                return
                ;;
            --output-dir-flat)
                COMPREPLY=($(compgen -P "$eq_prefix" -d -- "$cur"))
                return
                ;;
            -o|--output|--sfx-stub)
                COMPREPLY=($(compgen -P "$eq_prefix" -f -- "$cur"))
                return
                ;;
            --include|--exclude)
                return
                ;;
        esac
        if $split; then
            return
        fi
        if [[ $cur == -l* && $cur != -l ]]; then
            local pfx=-l val=${cur#-l}
            COMPREPLY=($(compgen -P "$pfx" -W "$presets" -- "$val"))
            return
        fi
        if [[ $cur == -* ]]; then
            COMPREPLY=($(compgen -W "$main_opts" -- "$cur"))
            return
        fi
        if (( cword == 1 )) && [[ -z $cur || bench == "$cur"* || gpu == "$cur"* ]]; then
            COMPREPLY=($(compgen -W "bench gpu" -- "$cur"))
        fi
    fi

    if $archive_input; then
        local archives=($(compgen -f -X '!*.@(fg|tar.fg)' -- "$cur"))
        local dirs=($(compgen -d -- "$cur"))
        if (( ${#archives[@]} + ${#dirs[@]} > 0 )); then
            COMPREPLY+=("${archives[@]}" "${dirs[@]}")
            return
        fi
    fi
    COMPREPLY+=($(compgen -f -- "$cur"))
}

complete -o filenames -o bashdefault -F _fulgur_complete fulgur
