"""Optional actual playback/microphone device; never labels packet arrival as audibility."""
import threading,time
from collections import deque
from .audio import rms


class DevicePlayout:
    def __init__(self,device=None,threshold=450.):
        from .resources import require_execution
        require_execution()
        import sounddevice as sd
        self.played=bytearray();self.dac_frames=[]
        self.lock=threading.Lock();self.chunks=bytearray();self.endpoint_ns=None;self.first_dac_ns=None;self.silence_frames=0;self.voiced=[];self.errors=[];self.threshold=threshold
        self.stream=sd.RawOutputStream(samplerate=8000,channels=1,dtype='int16',blocksize=160,device=device,callback=self.callback);self.stream.start()
    def push(self,data):
        with self.lock:
            self.chunks.extend(data)
            if len(self.chunks)>16000*2:self.errors.append('playout_buffer_overflow');self.chunks=self.chunks[-32000:]
    def arm(self,endpoint_ns):
        with self.lock:
            if not hasattr(self,'played'):self.played=bytearray();self.dac_frames=[]
            self.endpoint_ns=endpoint_ns;self.first_dac_ns=None;self.voiced=[];self.errors=[];self.chunks.clear();self.silence_frames=0
    def callback(self,outdata,frames,info,status):
        with self.lock:
            n=frames*2;data=bytes(self.chunks[:n]);del self.chunks[:n];data+=b'\0'*(n-len(data));outdata[:]=data
            delay=info.outputBufferDacTime-info.currentTime
            clock=time.perf_counter_ns()+int(delay*1e9) if 0<=delay<2 else None
            self.dac_frames.append({'sample_start':len(self.played)//2,'samples':frames,'clock_ns':clock,'errors':[str(status)] if status else []});self.played.extend(data)
            if self.endpoint_ns is not None:
                if status:self.errors.append(str(status))
                delay=info.outputBufferDacTime-info.currentTime
                if not 0<=delay<2:self.errors.append('invalid_device_clock');return
                dac=time.perf_counter_ns()+int(delay*1e9)
                if rms(data)<self.threshold:self.silence_frames+=1
                elif self.silence_frames<3:self.errors.append('ambiguous_audio_without_silent_boundary')
                if self.silence_frames>=3 and dac>=self.endpoint_ns and rms(data)>=self.threshold:
                    self.voiced.append(dac)
                    if len(self.voiced)>=3 and self.first_dac_ns is None:self.first_dac_ns=self.voiced[0]
                else:self.voiced=[]
    def measurement(self):
        with self.lock:
            return {'audible_first_packet_ms':(self.first_dac_ns-self.endpoint_ns)/1e6 if self.first_dac_ns and not self.errors else None,'latency_clock':'client_utterance_end_to_first_audible_reply','audibility_method':'PCM_RMS_three_frames_with_PortAudio_DAC_clock','playout_errors':list(self.errors)}
    def close(self,output=None):
        self.stream.stop();self.stream.close()
        if output is not None:
            from .audio import write_pcm_wav
            from .records import write_json
            from pathlib import Path
            write_pcm_wav(Path(output)/'client_playout.wav',self.played);write_json(Path(output)/'client_playout_clock.json',self.dac_frames)
class MicrophoneCapture:
    def __init__(self,loop,device=None):
        from .resources import require_execution
        require_execution()
        import asyncio,sounddevice as sd
        self.loop=loop;self.queue=asyncio.Queue(maxsize=100);self.errors=[]
        def callback(data,frames,info,status):
            if status:self.errors.append(str(status))
            delta=info.inputBufferAdcTime-info.currentTime;clock_errors=[str(status)] if status else []
            if not -2<delta<2:clock_errors.append('invalid_capture_clock');captured=None
            else:captured=time.perf_counter_ns()+int(delta*1e9)
            payload=bytes(data)
            def put():
                if self.queue.full():self.errors.append('capture_queue_overflow')
                else:self.queue.put_nowait((payload,captured,clock_errors))
            loop.call_soon_threadsafe(put)
        self.stream=sd.RawInputStream(samplerate=8000,channels=1,dtype='int16',blocksize=160,device=device,callback=callback);self.stream.start()
    async def next(self):return await self.queue.get()
    def close(self):self.stream.stop();self.stream.close()
