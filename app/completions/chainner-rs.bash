# bash completion for chainner-rs
_chainner_rs() {
    local cur prev
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    case "$prev" in
        --backend) COMPREPLY=( $(compgen -W "http://127.0.0.1:" -- "$cur") ); compopt -o nospace; return ;;
        --profile) COMPREPLY=( $(compgen -d -- "$cur") ); return ;;
        --screenshot) COMPREPLY=( $(compgen -f -X '!*.png' -- "$cur") $(compgen -d -- "$cur") ); return ;;
    esac
    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "--backend --profile --screenshot --run --self-test --version --help" -- "$cur") )
    else
        COMPREPLY=( $(compgen -f -X '!*.chn' -- "$cur") $(compgen -d -- "$cur") )
    fi
}
complete -o filenames -F _chainner_rs chainner-rs
