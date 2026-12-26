import sys
from neurogenesis.mind import free_talk_benchmark as F
g=F.get_mind
def off(*a,**k):
    m=g(*a,**k); m.gist=None; return m
F.get_mind=off
if __name__=='__main__': F.main(sys.argv[1:])
