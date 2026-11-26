"""One-to-one turn-bounded waveform alignment against actual client DAC frames."""
import json
from pathlib import Path
from .audio import read_pcm_wav,encode_mulaw,decode_mulaw


def candidates(reference,target,min_correlation=.97):
    import numpy as np
    r=np.frombuffer(reference,dtype='<i2').astype(float);t=np.frombuffer(target,dtype='<i2').astype(float)
    padded=np.pad(r,(0,(-len(r))%160));voiced=np.sqrt((padded.reshape(-1,160)**2).mean(axis=1))>=450 if len(padded) else np.array([],dtype=bool)
    starts=[i for i in range(max(0,len(voiced)-2)) if voiced[i:i+3].all()]
    if not starts:return [],'reference_has_no_three_voiced_frames'
    first=starts[0]*160;last=min(len(r),(int(np.flatnonzero(voiced)[-1])+1)*160);r=r[first:last]
    if len(t)<len(r):return [],'insufficient_waveform'
    centered=r-r.mean();norm=float(np.linalg.norm(centered))
    if norm<1:return [],'constant_reference'
    n=1<<(len(t)+len(r)-2).bit_length();conv=np.fft.irfft(np.fft.rfft(t,n)*np.fft.rfft(centered[::-1],n),n)[len(r)-1:len(t)]
    sums=np.concatenate(([0.],np.cumsum(t)));squares=np.concatenate(([0.],np.cumsum(t*t)));m=len(r)
    energy=np.maximum(squares[m:]-squares[:-m]-(sums[m:]-sums[:-m])**2/m,0.);scores=conv/np.maximum(np.sqrt(energy)*norm,1.);output=[];attempts=0;quiet_match=False
    while attempts<32 and len(scores):
        best=int(np.argmax(scores));peak=float(scores[best])
        if peak<min_correlation:break
        attempts+=1;scores[max(0,best-320):min(len(scores),best+321)]=-1
        actual=t[best:best+m];actual=np.pad(actual,(0,(-len(actual))%160));actual_voice=np.sqrt((actual.reshape(-1,160)**2).mean(axis=1))>=450
        actual_starts=[i for i in range(max(0,len(actual_voice)-2)) if actual_voice[i:i+3].all()]
        if not actual_starts:quiet_match=True;continue
        output.append({'matched':True,'target_audible_sample':best+actual_starts[0]*160,'target_last_voiced_sample':best+min(m,(int(np.flatnonzero(actual_voice)[-1])+1)*160),'reference_first_audible_sample':first,'reference_last_audible_sample':last,'correlation':peak})
    return sorted(output,key=lambda x:x['target_audible_sample']),None if output else ('target_not_audible' if quiet_match else 'waveform_mismatch')


def locate(reference,target,min_correlation=.97):
    matches,error=candidates(reference,target,min_correlation)
    if len(matches)!=1:return {'matched':False,'reason':error or 'multiple_matching_utterances'}
    return matches[0]


def clock_at(frames,sample):
    for f in frames:
        if f['sample_start']<=sample<f['sample_start']+f['samples']:
            if f.get('errors') or f.get('clock_ns') is None:return None
            return f['clock_ns']+int((sample-f['sample_start'])/8000*1e9)
    return None


def ordered_assignment(groups):
    """Accept only one chronological, nonoverlapping assignment of user utterances."""
    paths=[[]]
    for group in groups:
        following=[]
        for path in paths:
            end=path[-1]['target_last_voiced_sample'] if path else -1
            for item in group:
                if item['target_audible_sample']>=end:following.append(path+[item])
        paths=following
        # Typical test calls have tens of turns; reject excessive ambiguity conservatively.
        if len(paths)>1000:return None
        if not paths:return None
    return paths[0] if len(paths)==1 else None


def audit_call(turns,server_directory,client_directory):
    server=Path(server_directory);client=Path(client_directory);missing={'audible_first_packet_ms':None,'latency_clock':None,'playout_errors':['missing_waveform_or_clock']}
    ordered=sorted(turns,key=lambda t:t['turn'])
    files=[client/x for x in ['client_sent.wav','client_input_clock.json','client_playout.wav','client_playout_clock.json']]
    if any(not x.is_file() for x in files):return [dict(missing,turn=t['turn']) for t in ordered]
    outgoing=decode_mulaw(encode_mulaw(read_pcm_wav(client/'client_sent.wav')));playback=read_pcm_wav(client/'client_playout.wav')
    input_frames=json.loads((client/'client_input_clock.json').read_text());dac_frames=json.loads((client/'client_playout_clock.json').read_text());groups=[]
    for turn in ordered:
        path=server/('turn_'+str(turn['turn'])+'_user.wav')
        if not path.is_file():return [dict(missing,turn=t['turn']) for t in ordered]
        matches,_=candidates(read_pcm_wav(path),outgoing);groups.append(matches)
    assigned=ordered_assignment(groups)
    if assigned is None:return [{'turn':t['turn'],'audible_first_packet_ms':None,'latency_clock':None,'playout_errors':['ambiguous_or_missing_ordered_user_alignment']} for t in ordered]
    results=[];used_onsets=set()
    for i,(turn,user) in enumerate(zip(ordered,assigned)):
        endpoint_sample=user['target_last_voiced_sample']-1;endpoint_ns=clock_at(input_frames,endpoint_sample)
        next_start=clock_at(input_frames,assigned[i+1]['target_audible_sample']) if i+1<len(assigned) else None
        path=server/('turn_'+str(turn['turn'])+'_reply.wav')
        error=None;match=None
        if endpoint_ns is None:error='invalid_input_clock'
        elif i+1<len(assigned) and next_start is None:error='invalid_next_user_clock'
        elif not path.is_file():error='no_response_waveform'
        else:
            eligible=next((f['sample_start'] for f in dac_frames if f.get('clock_ns') is not None and f['clock_ns']>=endpoint_ns),None)
            if eligible is None:error='no_post_endpoint_playout'
            else:
                reference=decode_mulaw(encode_mulaw(read_pcm_wav(path)));matches,why=candidates(reference,playback[eligible*2:]);valid=[]
                for candidate in matches:
                    sample=eligible+candidate['target_audible_sample'];ns=clock_at(dac_frames,sample)
                    if ns is not None and ns>=endpoint_ns and (next_start is None or ns<next_start) and sample not in used_onsets:valid.append((candidate,sample,ns))
                if len(valid)==1:match=valid[0];used_onsets.add(match[1])
                else:error=why or 'missing_or_ambiguous_reply_in_current_turn_window'
        results.append({'turn':turn['turn'],'audible_first_packet_ms':(match[2]-endpoint_ns)/1e6 if match else None,'latency_clock':'client_utterance_end_to_first_audible_reply' if match else None,
            'audibility_method':'source_waveform_matched_to_PortAudio_DAC_trace','playout_errors':[error] if error else [],'waveform_correlation':match[0]['correlation'] if match else None,'window':'after_current_user_end_before_next_user_start','endpoint_method':'20ms_PCM_RMS_voiced_frames'})
    return results
