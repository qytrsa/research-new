"""Reconcile real live primary replies with label-blind canonical policy replay."""
import argparse,collections,json,wave
from pathlib import Path
from .grounded_followup_data import rows,save,sha
from .grounded_audio_analysis import METHODS
from .grounded_call_replay import ASSETS,validate_captured_signal
from speechlab.audio import encode_mulaw,decode_mulaw

def pcm8k(path):
    with wave.open(str(path),'rb') as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth())!=(8000,1,2):raise ValueError('Actual8k mono PCM16 trace required')
        return w.readframes(w.getnframes())

def run(prepared,live,offline,calibration,destination):
    prepared=Path(prepared);live=Path(live);offline=Path(offline);destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier live reconciliation')
    finished=json.loads((live/'complete.json').read_text(encoding='utf-8'));manifest=json.loads((live/'manifest.json').read_text(encoding='utf-8'))
    if not finished['complete'] or finished['actual_live_calls']!=80 or not manifest['complete']:raise ValueError('All80 actual live calls required')
    inputs=rows(prepared/'inputs.jsonl');labels={r['turn_id']:r for r in rows(prepared/'private_labels.jsonl')};expected={r['turn_id'] for r in inputs}
    captures=manifest['captures'];bycap={r['turn_id']:r for r in captures}
    if len(captures)!=80 or set(bycap)!=expected:raise ValueError('Live capture population mismatch')
    if len({c['sip_call_id'] for c in captures})!=80 or len({c['freeswitch_uuid'] for c in captures})!=80:raise ValueError('Distinct actual answered calls required')
    livecal=json.loads((live/'live_calibration_before_test.json').read_text(encoding='utf-8'))
    postcal=json.loads((Path(calibration)/'calibration.json').read_text(encoding='utf-8'))
    if livecal['threshold']!=postcal['threshold'] or livecal['test_labels_used']:raise ValueError('Live/offline development threshold mismatch')
    first_test=min(bycap[r['turn_id']]['call_started_at_unix'] for r in inputs if r['role']=='test')
    if livecal['generated_at_unix']>first_test:raise ValueError('Development calibration was not saved before first test call')
    operational=[r for r in rows(live/'live_policy_predictions.jsonl') if r['role']=='test']
    predicted=[r for r in rows(offline/'predictions.jsonl') if r['role']=='test' and r['order_seed']==20261114]
    def key(r):return r['turn_id'],r['method']
    a={key(r):r for r in operational};b={key(r):r for r in predicted}
    expected_cells={(r['turn_id'],m) for r in inputs if r['role']=='test' for m in METHODS}
    if len(operational)!=288 or len(predicted)!=288 or set(a)!=expected_cells or set(b)!=expected_cells:raise ValueError('Complete288 canonical matched shadow cells required')
    for k in expected_cells:
        if a[k]['query']!=b[k]['query'] or a[k]['ingest']!=b[k]['ingest'] or a[k]['prefix_ids']!=b[k]['prefix_ids']:raise ValueError('Actual live shadow differs from canonical replay')
    cases=[]
    for row in inputs:
        c=bycap[row['turn_id']];response=c['live_response'];directory=Path(c['recording']).parent
        if c['source_sha256']!=sha(Path(row['audio_path'])):raise ValueError('Caller source does not match frozen turn')
        if not c['full_source_echo_byte_exact'] or not c['server_channel_call_id_match']:raise ValueError('Missing actual full-source/channel binding')
        source=pcm8k(directory/'client_source_8k.wav');received=pcm8k(directory/'client_trace/client_received.wav')
        if received.find(decode_mulaw(encode_mulaw(source)))<0:raise ValueError('Saved client trace lacks the complete actual source echo')
        incoming=validate_captured_signal(source,pcm8k(c['recording']))
        if sha(Path(c['recording']))!=c['recording_sha256']:raise ValueError('Actual captured source changed')
        if row['role']=='test':
            q=b[(row['turn_id'],'continuous_record_earliest')]['query']
            if q['record_id']!=response['selected_earlier_record_id'] or q['answer_text']!=response['asr_caption_before_fallback']:raise ValueError('Voiced primary differs from computed primary')
        reply=Path(response['reply_wave_path'])
        if not reply.resolve().is_relative_to(ASSETS.resolve()):raise ValueError('Reply path is outside task assets')
        if sha(reply)!=response['reply_wave_sha256']:raise ValueError('Actually synthesized reply changed')
        packets=json.loads((directory/'client_trace/rtp_packets.json').read_text(encoding='utf-8'))
        boundary=response['client_rtp_reply_waveform_validation']['broadcast_requested_clock_ns']
        first_timestamp=packets[0]['rtp_timestamp']
        # Rebuild only packets that actually arrived after requesting the reply.
        # An earlier matching source fragment cannot satisfy this independent gate.
        after=sorted((p for p in packets if p['arrival_ns']>=boundary),key=lambda p:p['arrival_ns'])
        post_reply=b''.join(received[2*((p['rtp_timestamp']-first_timestamp)%(2**32)):
                    2*((p['rtp_timestamp']-first_timestamp)%(2**32))+2*p['samples']] for p in after)
        try:reply_check=validate_captured_signal(pcm8k(reply),post_reply)
        except ValueError:reply_check=None
        verified=response['reply_verified']
        if verified and reply_check is None:raise ValueError('Reported successful reply failed independent post-request waveform verification')
        g=labels[row['turn_id']];selected=response['selected_earlier_record_id'];target=g['target_first_previous_turn_id']
        cases.append({'turn_id':row['turn_id'],'role':row['role'],'expected_absent':g['expected_abstention'],
            'selected_record':selected,'expected_first_record':target,'exact_target_or_correct_refusal':selected==target,
            'reply_kind':response['reply_kind'],'empty_caption_fallback':response['reply_kind']=='transcription_failure',
            'source_record_correct_but_caption_empty':selected is not None and selected==target and response['reply_kind']=='transcription_failure',
            'source_wire_cosine':incoming['pcm_waveform_cosine'],'reply_wire_cosine':reply_check['pcm_waveform_cosine'] if reply_check is not None else None,
            'reply_verified':verified,'complete_saved_reply_found_despite_runtime_failure':not verified and reply_check is not None,
            'source_transport_attempts_for_case':c['source_transport_attempts_for_case'],
            'correct_record_caption_or_refusal_delivered':selected==target and verified and response['reply_kind']!='transcription_failure'})
    test=[r for r in cases if r['role']=='test']
    verified_count=sum(r['reply_verified'] for r in cases)
    if finished['verified_replies']!=verified_count or finished['failed_replies']!=80-verified_count or finished['all_replies_verified']!=(verified_count==80):raise ValueError('Live completion counter disagrees with actual case outcomes')
    if manifest['verified_client_replies']!=verified_count or manifest['all_client_replies_verified']!=(verified_count==80):raise ValueError('Manifest reply counter disagrees with actual case outcomes')
    first_source=sum(r['source_transport_attempts_for_case']==1 for r in cases)
    first_reply=sum(r['source_transport_attempts_for_case']==1 and r['reply_verified'] for r in cases)
    attempts=rows(live/'transport_attempts.jsonl')
    if len(attempts)!=finished['transport_invocations'] or len(attempts)!=manifest['transport_invocations']:raise ValueError('Transport invocation count mismatch')
    for case in cases:
        observed=[a for a in attempts if a['turn_id']==case['turn_id']]
        if [a['attempt'] for a in observed]!=list(range(1,case['source_transport_attempts_for_case']+1)) or not 1<=len(observed)<=3:raise ValueError('Invalid retained source retry sequence')
        if any(a['source_and_cpu_case_complete'] for a in observed[:-1]) or not observed[-1]['source_and_cpu_case_complete']:raise ValueError('Retry after completed CPU case or no completed source')
    for metadata in [finished,manifest]:
        if metadata['first_invocation_source_valid_cases']!=first_source or metadata['first_invocation_verified_replies']!=first_reply:raise ValueError('First-invocation availability counter mismatch')
    summary={'complete':True,'actual_live_calls':80,'held_out_test_calls':48,'test_shadow_cells_reconciled':288,
         'development_calibration_before_first_test_call_verified':True,'live_and_offline_threshold_identical':True,
         'all_source_echoes_recovered_from_actual_saved_client_audio':True,'all_server_captures_reverified':True,
         'reply_verification_outcomes_reconciled':True,'all_reply_attempts_evaluated_using_post_request_packets':True,
         'all_reported_successful_replies_pass_post_request_waveform_reverification':True,
         'verified_client_replies':sum(r['reply_verified'] for r in cases),'failed_client_replies':sum(not r['reply_verified'] for r in cases),
         'transport_invocations':len(attempts),'source_retry_invocations':len(attempts)-80,
         'first_invocation_source_valid_cases':first_source,'first_invocation_verified_replies':first_reply,
         'test_first_invocation_source_valid_cases':sum(r['source_transport_attempts_for_case']==1 for r in test),
         'test_first_invocation_verified_replies':sum(r['source_transport_attempts_for_case']==1 and r['reply_verified'] for r in test),
         'test_verified_client_replies':sum(r['reply_verified'] for r in test),'test_failed_client_replies':sum(not r['reply_verified'] for r in test),
         'test_generated_reply_kinds':dict(collections.Counter(r['reply_kind'] for r in test)),
         'test_correct_record_caption_or_refusal_delivered':sum(r['correct_record_caption_or_refusal_delivered'] for r in test),
         'complete_saved_replies_despite_runtime_failures':sum(r['complete_saved_reply_found_despite_runtime_failure'] for r in cases),
         'test_source_record_correct_but_caption_empty':sum(r['source_record_correct_but_caption_empty'] for r in test),
         'test_exact_target_or_refusal_correct':sum(r['exact_target_or_correct_refusal'] for r in test),
         'min_source_wire_cosine':min(r['source_wire_cosine'] for r in cases),'min_reply_wire_cosine':min((r['reply_wire_cosine'] for r in cases if r['reply_wire_cosine'] is not None),default=None),
         'human_source_record_selection_not_open_qa_semantic_accuracy':True,'actual_primary_policies_voiced':1,
         'shadow_methods_are_not_separately_dialed_systems':True,'audible_latency_measured':False,'model_calls_in_reconciliation':0}
    destination.mkdir(parents=True);save(destination/'summary.json',summary)
    from .grounded_followup_data import write_rows
    write_rows(destination/'per_call_reconciled.jsonl',cases);print(json.dumps(summary),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--live',type=Path,required=True);p.add_argument('--offline',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args();run(a.prepared,a.live,a.offline,a.calibration,a.destination)

if __name__=='__main__':main()
