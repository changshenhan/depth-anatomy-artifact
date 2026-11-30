#!/bin/bash
# run_all.sh - one-click reproduction of every sweep in the paper.
# Requires: llama.cpp patched with the three DIM-XCHG operators (see patches/),
#           the five GGUF models in ~/models/, pride_news.txt corpus.
# Usage: bash run_all.sh            (runs everything, ~30-40 h CPU)
#        bash run_all.sh mobilellm  (MobileLLM ladder only, ~6 h)
#        bash run_all.sh crossfam   (cross-family set only, ~8 h)
set -u
cd ~/llama-law-src
CORPUS=~/models/pride_news.txt
THREADS=${THREADS:-14}
CHUNKS=${CHUNKS:-30}
LOG=run_all_$(date +%s).log
say(){ echo "=== $1 ===" | tee -a $LOG; }
run(){ local env="$1"; shift; local m="$1"; shift
  eval "$env ./build/bin/llama-perplexity -m $m -f $CORPUS -t $THREADS -ngl 0 --chunks $CHUNKS" 2>&1 \
    | grep -ai "Final estimate" | tail -1 | tee -a $LOG; }

for MODEL in "$@"; do :; done
[ $# -eq 0 ] && set -- mobilellm crossfam

for WHAT in "$@"; do
  if [ "$WHAT" = mobilellm ]; then
    M=~/models/mobilellm-125m-std.Q8_0.gguf
    say "mobilellm-125m baseline"; run "" $M
    say "mobilellm-125m replay map (k=0..28)"
    for k in $(seq 0 28); do say "replay k=$k"; run "LLAMA_ALIAS_PAIR=$k" $M; done
    say "mobilellm-125m delete keys (0,4,8) + repeats (6:9, 5:9, 3:4)"
    for z in 0 4 8; do say "delete k=$z"; run "LLAMA_ZERO_LAYERS=$z" $M; done
    for s in "6:9" "5:9" "3:4"; do say "repeat $s"; run "LLAMA_BLOCK_REPEAT=$s" $M; done
  fi
  if [ "$WHAT" = crossfam ]; then
    say "qwen2.5-0.5b baseline + replay map + keys"
    Q=~/models/qwen2.5-0.5b-q8_0.gguf
    run "" $Q
    for k in $(seq 0 22); do say "qwen replay k=$k"; run "LLAMA_ALIAS_PAIR=$k" $Q; done
    for z in 0 4 8; do say "qwen delete k=$z"; run "LLAMA_ZERO_LAYERS=$z" $Q; done
    for s in "6:9" "5:9"; do say "qwen repeat $s"; run "LLAMA_BLOCK_REPEAT=$s" $Q; done
    say "tinyllama-1.1b baseline + replay map + keys"
    T=~/models/tinyllama-1.1b-q8_0.gguf
    run "" $T
    for k in $(seq 0 20); do say "tiny replay k=$k"; run "LLAMA_ALIAS_PAIR=$k" $T; done
    for z in 0 4 8; do say "tiny delete k=$z"; run "LLAMA_ZERO_LAYERS=$z" $T; done
    for s in "6:9" "5:9" "3:4"; do say "tiny repeat $s"; run "LLAMA_BLOCK_REPEAT=$s" $T; done
    say "llama-3.2-1b baseline + replay map + keys"
    L=~/models/llama-3.2-1b-q8_0.gguf
    run "" $L
    for k in $(seq 0 14); do say "l32 replay k=$k"; run "LLAMA_ALIAS_PAIR=$k" $L; done
    for z in 0 4 8; do say "l32 delete k=$z"; run "LLAMA_ZERO_LAYERS=$z" $L; done
    for s in "6:9" "5:9" "3:4"; do say "l32 repeat $s"; run "LLAMA_BLOCK_REPEAT=$s" $L; done
  fi
done
say "ALL DONE — see $LOG"
