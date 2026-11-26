"""PCM/G.711 utilities plus reproducible derived-channel preparation."""
import array,io,math,sys,wave


def pcm_samples(data):
    if len(data)%2:raise ValueError('Odd PCM16 byte count')
    a=array.array('h');a.frombytes(data)
    if sys.byteorder!='little':a.byteswap()
    return a


def pcm_bytes(samples):
    a=array.array('h',(max(-32768,min(32767,int(x))) for x in samples))
    if sys.byteorder!='little':a.byteswap()
    return a.tobytes()


def linear_to_mulaw(sample):
    value=int(sample);sign=0x80 if value<0 else 0
    if value<0:value=-value
    value=min(value,32635)+132
    exponent=max(0,min(7,value.bit_length()-8));mantissa=(value>>(exponent+3))&15
    return (~(sign|(exponent<<4)|mantissa))&255


def mulaw_to_linear(value):
    value=(~int(value))&255
    x=(((value&15)<<3)+132)<<((value>>4)&7)
    return 132-x if value&0x80 else x-132


def encode_mulaw(data):return bytes(linear_to_mulaw(x) for x in pcm_samples(data))
def decode_mulaw(data):return pcm_bytes(mulaw_to_linear(x) for x in data)
def rms(data):
    x=pcm_samples(data)
    return math.sqrt(sum(v*v for v in x)/len(x)) if x else 0.


def read_pcm_wav(path,rate=8000):
    with wave.open(str(path),'rb') as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,rate):raise ValueError('Expected mono PCM16 '+str(rate)+'Hz WAV')
        data=w.readframes(w.getnframes())
        if len(data)!=w.getnframes()*2:raise ValueError('Truncated WAV')
        return data


def write_pcm_wav(path,data,rate=8000):
    with wave.open(str(path),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(rate);w.writeframes(data)


def derive_channel(source,destination,condition,seed=42,snr_db=10.,rt60=.25):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly,fftconvolve
    x,rate=sf.read(source,dtype='float32',always_2d=True)
    if x.shape[1]!=1:raise ValueError('Select a mono speaker channel first')
    x=x[:,0];g=math.gcd(rate,8000);x=resample_poly(x,8000//g,rate//g)
    rng=np.random.default_rng(seed)
    if condition=='strong_degradation':
        n=max(1,int(rt60*8000));impulse=rng.normal(size=n)*np.exp(-np.arange(n)*6.907755/(rt60*8000))
        impulse[0]+=1;impulse/=np.sqrt(np.sum(impulse**2));x=fftconvolve(x,impulse)[:len(x)]
        noise=rng.normal(size=len(x));power=np.mean(x*x);noise*=np.sqrt(power/(10**(snr_db/10)*max(np.mean(noise*noise),1e-12)));x=x+noise
    elif condition!='telephone':raise ValueError(condition)
    # Mu-law codec round trip; peak normalization is a declared channel transform.
    peak=max(1.,float(np.max(np.abs(x)))) if len(x) else 1.
    pcm=pcm_bytes((x/peak*32767).astype(np.int16));data=decode_mulaw(encode_mulaw(pcm));write_pcm_wav(destination,data,8000)
    return {'kind':'derived_not_live_telephone','codec':'PCMU_roundtrip','output_rate':8000,'condition':condition,'seed':seed,'snr_db':snr_db if condition=='strong_degradation' else None,'rt60_s':rt60 if condition=='strong_degradation' else None,'peak_scale':peak}
