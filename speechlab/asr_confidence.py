"""Actual ASR word probabilities when available; explicit lexical fallback otherwise."""
import re


def least_confident_entity(entities,transcript,catalogue):
    normalize=lambda x:''.join(re.findall('[a-z0-9]',x.casefold()))
    words=transcript.get('words',[]);observations=[]
    for entity in entities:
        target=normalize(entity);matched=[]
        for i in range(len(words)):
            current=''
            for j in range(i,min(len(words),i+8)):
                current+=normalize(words[j]['text'])
                if current==target:matched.append(min(w['probability'] for w in words[i:j+1]));break
                if len(current)>len(target):break
        if matched:confidence=min(matched);source='minimum_matched_ASR_word_probability_uncalibrated'
        else:confidence=1. if entity in catalogue else .4;source='catalogue_membership_heuristic_not_ASR_posterior'
        observations.append({'entity':entity,'confidence':confidence,'source':source})
    return min(observations,key=lambda r:r['confidence']) if observations else {'entity':None,'confidence':1.,'source':'no_entity_detected'}
