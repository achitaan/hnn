import numpy as np,glob,os,re,pickle
from multiprocessing import Pool
from scipy.io import wavfile
R='/home/user/montrealcorpustools/aligned-librispeech/'
SR=16000;HOP=80;WIN=400   # 5 ms
def mel(n=24):
    m=lambda f:2595*np.log10(1+f/700);im=lambda x:700*(10**(x/2595)-1)
    e=im(np.linspace(m(80),m(7600),n+2));f=np.linspace(0,8000,257)
    return np.array([np.clip(np.minimum((f-a)/(b-a),(c-f)/(c-b)),0,None) for a,b,c in zip(e,e[1:],e[2:])])
M=mel()
def tiers(p):
    t=open(p,encoding='utf8').read().split('item [')[2:];out=[]
    for x in t: out.append([(float(a),float(b),c) for a,b,c in re.findall(r'xmin = ([\d.]+) *\n\s*xmax = ([\d.]+) *\n\s*text = "(.*?)"',x)])
    return out
def one(p):
    k=os.path.basename(p)[:-4];sp=k.split('-')[0];tg=R+f'librispeech_aligned/{sp}/{k}.TextGrid'
    if not os.path.exists(tg):return None
    _,x=wavfile.read(p);x=x.astype(float)/32768;x=np.append(x[0],x[1:]-.97*x[:-1])
    n=(len(x)-WIN)//HOP+1;ix=np.arange(WIN)[None]+HOP*np.arange(n)[:,None]
    P=np.abs(np.fft.rfft(x[ix]*np.hamming(WIN),512))**2
    return k,np.log(P@M.T+1e-8).astype(np.float32),tiers(tg)
if __name__=='__main__':
    fs=sorted(glob.glob(R+'librispeech_test_clean/*/*.wav'))
    with Pool(4) as pool: D=[d for d in pool.imap(one,fs,chunksize=20) if d]
    pickle.dump(D,open('/tmp/audio.pkl','wb'));print(len(fs),len(D),D[0][2],D[0][1].shape)
