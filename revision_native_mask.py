"""XGrammar C++ matching with its supported torch_native mask on ARM CUDA."""
class NativeLogitsProcessor:
    def __init__(self,compiled):
        self.compiled=compiled;self.matchers=None;self.bitmask=None;self.prefilled=False

    def __call__(self,input_ids,scores):
        import xgrammar as xgr
        batch=input_ids.shape[0];vocab=self.compiled.tokenizer_info.vocab_size
        if self.matchers is None:
            self.matchers=[xgr.GrammarMatcher(self.compiled) for _ in range(batch)]
            self.bitmask=xgr.allocate_token_bitmask(batch,vocab)
        if batch!=len(self.matchers):raise RuntimeError('Grammar batch changed')
        if self.prefilled:
            for i,matcher in enumerate(self.matchers):
                if not matcher.is_terminated() and not matcher.accept_token(input_ids[i,-1].item()):raise RuntimeError('Sampled token violates declared grammar')
        self.prefilled=True
        for i,matcher in enumerate(self.matchers):
            if not matcher.is_terminated():matcher.fill_next_token_bitmask(self.bitmask,i)
        xgr.apply_token_bitmask_inplace(scores,self.bitmask.to(scores.device),vocab_size=vocab,backend='torch_native')
        return scores
