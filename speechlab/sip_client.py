"""Direct UDP SIP/PCMU test endpoint. Actual calls require the execution gate."""
import asyncio,hashlib,json,os,re,secrets,socket,struct,time,uuid
from pathlib import Path
from .audio import encode_mulaw,decode_mulaw,read_pcm_wav,write_pcm_wav,rms
from .records import write_json
from .resources import require_execution


def parse_sip(packet):
    head,_,body=packet.decode('utf-8',errors='replace').partition('\r\n\r\n');lines=head.split('\r\n');headers={}
    for line in lines[1:]:
        if ':' in line:
            key,value=line.split(':',1);headers.setdefault(key.lower(),[]).append(value.strip())
    return lines[0],headers,body


def one(headers,key):return headers[key.lower()][0]


def digest_authorization(challenge,username,password,method,uri):
    values={m[0].lower():m[1] or m[2] for m in re.findall(r'(\w+)=(?:"([^"]*)"|([^,\s]+))',challenge)}
    if values.get('algorithm','MD5').upper()!='MD5':raise ValueError('This endpoint supports SIP Digest MD5 only')
    h=lambda text:hashlib.md5(text.encode()).hexdigest();realm=values['realm'];nonce=values['nonce'];cnonce=secrets.token_hex(8);ha1=h(username+':'+realm+':'+password);ha2=h(method+':'+uri)
    qops=values.get('qop','').split(',')
    if values.get('qop') and 'auth' not in [q.strip() for q in qops]:raise ValueError('Unsupported digest qop')
    response=h(ha1+':'+nonce+':00000001:'+cnonce+':auth:'+ha2) if values.get('qop') else h(ha1+':'+nonce+':'+ha2)
    fields=f'Digest username="{username}", realm="{realm}", nonce="{nonce}", uri="{uri}", response="{response}"'
    if values.get('qop'):fields+=f', algorithm=MD5, qop=auth, nc=00000001, cnonce="{cnonce}"'
    if values.get('opaque'):fields+=', opaque="'+values['opaque']+'"'
    return fields


def rtp_payload(packet):
    if len(packet)<12 or packet[0]>>6!=2:raise ValueError('Invalid RTP')
    offset=12+4*(packet[0]&15)
    if packet[0]&16:
        if len(packet)<offset+4:raise ValueError('RTP extension truncated')
        offset+=4+4*struct.unpack('!H',packet[offset+2:offset+4])[0]
    end=len(packet)-(packet[-1] if packet[0]&32 else 0)
    if end<offset:raise ValueError('RTP header exceeds packet')
    return packet[1]&127,struct.unpack('!H',packet[2:4])[0],struct.unpack('!I',packet[4:8])[0],packet[offset:end]


class QueueDatagram(asyncio.DatagramProtocol):
    def __init__(self):self.queue=asyncio.Queue()
    def connection_made(self,transport):self.transport=transport
    def datagram_received(self,data,address):self.queue.put_nowait((data,address,time.perf_counter_ns()))


class SIPCall:
    def __init__(self,config,trial_id,sip_call_id=None):
        self.config=config;self.trial_id=trial_id;self.call_id=sip_call_id or uuid.uuid4().hex+'@speechlab';self.tag=secrets.token_hex(6);self.cseq=0;self.remote_to=None;self.contact=None;self.rtp_packets=[];self.receiver_events=[];self.endpoint_ns=None;self.first_received_ns=None;self.first_voiced=[];self.bye_seen=asyncio.Event();self.playout=None;self.sent_pcm=bytearray();self.input_frames=[]
    async def open(self):
        require_execution();loop=asyncio.get_running_loop();bind=self.config.get('bind_ip','127.0.0.1')
        self.sip_transport,self.sip=await loop.create_datagram_endpoint(QueueDatagram,local_addr=(bind,0));self.rtp_transport,self.rtp=await loop.create_datagram_endpoint(QueueDatagram,local_addr=(bind,0));self.sip_port=self.sip_transport.get_extra_info('sockname')[1];self.rtp_port=self.rtp_transport.get_extra_info('sockname')[1]
        self.address=(self.config['server'],self.config.get('port',5060));self.advertised=self.config.get('advertised_ip',bind);self.domain=self.config.get('domain',self.config['server']);self.uri='sip:'+self.config.get('extension','9199')+'@'+self.domain;self.from_header='<sip:'+self.config['username']+'@'+self.domain+'>;tag='+self.tag
    def request(self,method,body='',authorization=None,branch=None,cseq=None):
        seq=self.cseq if cseq is None else cseq;branch=branch or 'z9hG4bK'+secrets.token_hex(8);uri=self.contact or self.uri
        headers=[method+' '+uri+' SIP/2.0','Via: SIP/2.0/UDP '+self.advertised+':'+str(self.sip_port)+';branch='+branch+';rport','Max-Forwards: 70','From: '+self.from_header,'To: '+(self.remote_to or '<'+self.uri+'>'),'Call-ID: '+self.call_id,'CSeq: '+str(seq)+' '+method,'Contact: <sip:'+self.config['username']+'@'+self.advertised+':'+str(self.sip_port)+'>','X-Trial-ID: '+self.trial_id,'User-Agent: SpeechMemory-controlled-client','Content-Type: application/sdp' if body else 'Content-Type: text/plain']
        if authorization:headers.append(authorization)
        headers.append('Content-Length: '+str(len(body.encode())));return ('\r\n'.join(headers)+'\r\n\r\n'+body).encode()
    async def transaction(self,method,body='',authorization=None):
        self.cseq+=1;seq=self.cseq;branch='z9hG4bK'+secrets.token_hex(8);packet=self.request(method,body,authorization,branch,seq);deadline=time.monotonic()+30;interval=.5;provisional=False
        while time.monotonic()<deadline:
            if not provisional:self.sip_transport.sendto(packet,self.address)
            try:
                while True:
                    raw,address,_=await asyncio.wait_for(self.sip.queue.get(),interval)
                    start,headers,reply=parse_sip(raw)
                    if start.startswith('BYE '):self.respond_bye(headers,address);continue
                    if not start.startswith('SIP/2.0') or headers.get('call-id',[''])[0]!=self.call_id or headers.get('cseq',[''])[0]!=str(seq)+' '+method:continue
                    code=int(start.split()[1])
                    if code<200:provisional=True;continue
                    if method=='INVITE':
                        old_to=self.remote_to;self.remote_to=one(headers,'to')
                        if code==200 and headers.get('contact'):
                            contact=one(headers,'contact');self.contact=re.search(r'<([^>]+)>',contact).group(1) if '<' in contact else contact.split(';')[0]
                        self.sip_transport.sendto(self.request('ACK',branch=branch if code>=300 else None,cseq=seq),address)
                        if code>=300:self.remote_to=old_to
                    return code,headers,reply
            except asyncio.TimeoutError:interval=min(4.,interval*2)
        raise TimeoutError('SIP '+method+' transaction timed out; check channel before retry')
    def respond_bye(self,headers,address):
        lines=['SIP/2.0 200 OK']
        for key in ['via','from','to','call-id','cseq']:
            for value in headers.get(key,[]):lines.append(key+': '+value)
        lines+=['Content-Length: 0','',''];self.sip_transport.sendto('\r\n'.join(lines).encode(),address);self.bye_seen.set()
    async def invite(self):
        sdp='v=0\r\no=speechlab 1 1 IN IP4 '+self.advertised+'\r\ns=controlled-research\r\nc=IN IP4 '+self.advertised+'\r\nt=0 0\r\nm=audio '+str(self.rtp_port)+' RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\na=ptime:20\r\na=sendrecv\r\n'
        code,headers,body=await self.transaction('INVITE',sdp)
        if code in {401,407}:
            password=os.environ.get(self.config.get('password_env','SIP_PASSWORD'))
            if password is None:raise ValueError('SIP password environment variable missing')
            challenge=one(headers,'www-authenticate' if code==401 else 'proxy-authenticate');auth=digest_authorization(challenge,self.config['username'],password,'INVITE',self.uri)
            code,headers,body=await self.transaction('INVITE',sdp,('Authorization: ' if code==401 else 'Proxy-Authorization: ')+auth)
        if code!=200:raise RuntimeError('SIP INVITE failed: '+str(code))
        self.invite_seq=self.cseq;self.remote_to=one(headers,'to');contact=one(headers,'contact');self.contact=re.search(r'<([^>]+)>',contact).group(1) if '<' in contact else contact.split(';')[0]
        if 'record-route' in headers:raise ValueError('Direct local endpoint does not support SIP proxy route sets')
        ip=re.search(r'^c=IN IP4 (\S+)',body,re.M);port=re.search(r'^m=audio (\d+) RTP/AVP ([^\r\n]+)',body,re.M)
        if not ip or not port or '0' not in port.group(2).split():raise ValueError('Server did not negotiate PCMU')
        self.media_address=(ip.group(1),int(port.group(1)));self.seq=secrets.randbelow(65536);self.timestamp=secrets.randbelow(2**32);self.ssrc=secrets.randbelow(2**32)
        self.receiver_task=asyncio.create_task(self.receive_rtp());self.sip_watch=asyncio.create_task(self.watch_sip())
    async def watch_sip(self):
        while True:
            raw,address,_=await self.sip.queue.get();start,headers,_=parse_sip(raw)
            if start.startswith('BYE ') and headers.get('call-id',[''])[0]==self.call_id:self.respond_bye(headers,address);return
            # retransmitted INVITE 200 needs another ACK
            if start.startswith('SIP/2.0 200') and headers.get('call-id',[''])[0]==self.call_id and headers.get('cseq',[''])[0]==str(self.invite_seq)+' INVITE':self.sip_transport.sendto(self.request('ACK'),address)
    async def receive_rtp(self):
        while True:
            packet,address,arrival=await self.rtp.queue.get()
            if address!=self.media_address:continue
            try:pt,seq,timestamp,payload=rtp_payload(packet)
            except ValueError:continue
            if pt!=0:continue
            pcm=decode_mulaw(payload);self.rtp_packets.append((arrival,seq,timestamp,pcm))
            if self.playout:self.playout.push(pcm)
            if self.endpoint_ns is not None and arrival>=self.endpoint_ns:
                if rms(pcm)>=self.config.get('audibility_threshold',450):
                    self.first_voiced.append(arrival)
                    if len(self.first_voiced)>=3 and self.first_received_ns is None:self.first_received_ns=self.first_voiced[0]
                else:self.first_voiced=[]
    def send_frame(self,pcm,captured_ns=None):
        self.input_frames.append({"sample_start":len(self.sent_pcm)//2,"samples":len(pcm)//2,"clock_ns":captured_ns if captured_ns is not None else time.perf_counter_ns(),"errors":[]});self.sent_pcm.extend(pcm)
        packet=struct.pack('!BBHII',0x80,0,self.seq,self.timestamp,self.ssrc)+encode_mulaw(pcm)
        self.rtp_transport.sendto(packet,self.media_address);self.seq=(self.seq+1)%65536;self.timestamp=(self.timestamp+len(pcm)//2)%(2**32)
    def mark_endpoint(self,ns):
        self.endpoint_ns=ns;self.first_received_ns=None;self.first_voiced=[]
        if self.playout:self.playout.arm(ns)
    async def utterance(self,path,timeout=30):
        pcm=read_pcm_wav(path);start=time.perf_counter();last_voice=None
        voiced=[i for i,pos in enumerate(range(0,len(pcm),320)) if rms(pcm[pos:pos+320])>=self.config.get('audibility_threshold',450)]
        if not voiced:raise ValueError('Script utterance contains no audible speech')
        last_index=voiced[-1]
        for i,pos in enumerate(range(0,len(pcm),320)):
            frame=pcm[pos:pos+320];frame+=b'\0'*(320-len(frame));self.send_frame(frame)
            if rms(frame)>=self.config.get('audibility_threshold',450):last_voice=time.perf_counter_ns()+20_000_000
            if i==last_index:self.mark_endpoint(last_voice)
            await asyncio.sleep(max(0.,start+(i+1)*.02-time.perf_counter()))
        if last_voice is None:raise ValueError('Script utterance contains no audible speech')
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline and not self.bye_seen.is_set():
            self.send_frame(b'\0'*320)
            # Playback device latency is authoritative when configured; RTP arrival remains a proxy.
            metric=self.playout.measurement() if self.playout else None
            if metric and metric.get('audible_first_packet_ms') is not None:break
            if not self.playout and self.first_received_ns is not None:break
            await asyncio.sleep(.02)
        result={'client_endpoint_ns':last_voice,'received_first_non_silent_ms':(self.first_received_ns-last_voice)/1e6 if self.first_received_ns else None,'audible_first_packet_ms':None,'latency_clock':None,'audibility_method':'receiver_proxy_only'}
        if self.playout:result.update(self.playout.measurement())
        return result
    async def close(self,output):
        if hasattr(self,'sip_watch'):self.sip_watch.cancel()
        if hasattr(self,'receiver_task'):self.receiver_task.cancel()
        if hasattr(self,'remote_to') and self.remote_to and not self.bye_seen.is_set():
            try:await self.transaction('BYE')
            except Exception:pass
        if hasattr(self,'sip_transport'):self.sip_transport.close()
        if hasattr(self,'rtp_transport'):self.rtp_transport.close()
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        write_pcm_wav(output/'client_sent.wav',self.sent_pcm);write_json(output/'client_input_clock.json',self.input_frames)
        if self.playout:self.playout.close(output)
        if self.rtp_packets:
            first=self.rtp_packets[0][2];ordered=sorted(self.rtp_packets,key=lambda r:(r[2]-first)%(2**32));data=bytearray();events=[]
            for arrival,seq,timestamp,pcm in ordered:
                position=(timestamp-first)%(2**32)
                if position>8000*600:continue
                if position*2>len(data):data.extend(b'\0'*(position*2-len(data)))
                end=position*2+len(pcm)
                if end>len(data):data.extend(b'\0'*(end-len(data)))
                data[position*2:end]=pcm;events.append({'arrival_ns':arrival,'seq':seq,'rtp_timestamp':timestamp,'samples':len(pcm)//2})
            output=Path(output);output.mkdir(parents=True,exist_ok=True);write_pcm_wav(output/'client_received.wav',data);write_json(output/'rtp_packets.json',events)
