# fish completion for chainner-rs
complete -c chainner-rs -l backend -x -d 'Use an already running backend (URL)'
complete -c chainner-rs -l profile -x -a '(__fish_complete_directories)' -d 'Directory for settings and data'
complete -c chainner-rs -l screenshot -r -F -d 'Save the window as PNG and quit'
complete -c chainner-rs -l run -d 'With --screenshot: run the chain first'
complete -c chainner-rs -l self-test -d 'Run internal checks and exit'
complete -c chainner-rs -l version -d 'Print the version'
complete -c chainner-rs -s h -l help -d 'Show help'
complete -c chainner-rs -k -x -a '(__fish_complete_suffix .chn)'
