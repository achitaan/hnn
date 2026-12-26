export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NEUROGENESIS_BRAINS=/tmp/joined2 PYTHONPATH=/tmp/fin BRAINS=/tmp/joined2
J=/tmp/joined2; S=1001,1002,1003,1004,1005,1006,1007,1008
while pgrep -f w/raise.py >/dev/null; do sleep 2; done
r(){ n=$1; shift; [ -f /tmp/g/$n.ok ] && return; echo "$n start $(date +%T)" >> /tmp/g/q; "$@" > /tmp/g/$n.log 2>&1 && touch /tmp/g/$n.ok; echo "$n end $? $(date +%T)" >> /tmp/g/q; }
cd /tmp/fin
r talk python /tmp/mb.py /tmp/g/talk.json 4 "one talk"
cd /tmp/main; PYTHONPATH=/tmp/main BRAINS=/tmp/brains r talkmain python /tmp/mb.py /tmp/g/talkmain.json 4 "one talk"
cd /tmp/fin
r free python -m neurogenesis.mind.free_talk_benchmark --final --wordings final_3 --dir $J --workers 4 --out /tmp/g/free.json
r freeoff python /tmp/w/freeoff.py --final --wordings final_3 --dir $J --workers 4 --out /tmp/g/freeoff.json
r memory python -m neurogenesis.mind.memory_benchmark --final --with-stories --dir $J --workers 3 --out /tmp/g/memory.json
cd /tmp/main; PYTHONPATH=/tmp/main r memorymain python -m neurogenesis.mind.memory_benchmark --final --dir /tmp/brains --workers 4 --out /tmp/g/memorymain.json
cd /tmp/fin
r qwen python /tmp/lm/brain_extra.py which,talk,untold $S 4 /tmp/g/qwen.jsonl
r language python -m neurogenesis.language_test.run every_skill --final --workers 4 --note "round 3 joined, everyday listener mended" --out /tmp/g/language.json
r hearing python -m neurogenesis.hearing.whole_benchmark --final --ways typed asks --dir $J --workers 3 --keep /tmp/g/hearing.d --out /tmp/g/hearing.json
r photos python -m neurogenesis.photos.asking_benchmark --final --minds $J/minds --photos /tmp/sight --conditions whole --workers 4 --out /tmp/g/photos.json
r stories python -m neurogenesis.speaking.fuller_benchmark --final --dir $J --workers 4 --out /tmp/g/stories.json
