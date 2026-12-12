"""Lossless train-only subwords for lexemes that have no whole-token ID."""
from collections import Counter
from functools import lru_cache

from .lex import BYTE_START, IDENT, LEXEME, LEX_START, Vocabulary


def join_pair(parts, pair):
    first,second=pair
    result=[]
    i=0
    while i<len(parts):
        if i+1<len(parts) and parts[i]==first and parts[i+1]==second:
            result.append(first+second)
            i+=2
        else:
            result.append(parts[i])
            i+=1
    return tuple(result)


def learn_merges(counts, known, limit):
    """Choose deterministic frequency-weighted merges within rare identifiers."""
    words={tuple(word):n for word,n in counts.items()
           if len(word)>=2 and len(word)<=80 and IDENT.fullmatch(word) and word not in known}
    pairs=[]
    new=set()
    blocked=set()
    attempts=0
    while len(new)<limit and attempts<2*limit:
        frequency=Counter()
        for parts,n in words.items():
            for pair in zip(parts,parts[1:]):
                if pair not in blocked:
                    frequency[pair]+=n
        if not frequency:
            break
        pair,weight=min(frequency.items(),key=lambda kv:(-kv[1],kv[0]))
        if weight<3:
            break
        blocked.add(pair)
        pairs.append(pair)
        combined="".join(pair)
        if combined not in known:
            new.add(combined)
        following=Counter()
        for parts,n in words.items():
            following[join_pair(parts,pair)]+=n
        words=following
        attempts+=1
    return pairs,list(dict.fromkeys("".join(p) for p in pairs if "".join(p) not in known))


class HybridVocabulary(Vocabulary):
    def __init__(self,tokens,symbols=0,arg_slots=0,arg_control=False,merges=()):
        super().__init__(tokens,symbols,arg_slots,arg_control)
        self.merges=tuple(tuple(p) for p in merges)
        self.ranks={pair:i for i,pair in enumerate(self.merges)}
        self._split=lru_cache(maxsize=16384)(self._decompose)

    @classmethod
    def fit(cls,texts,max_tokens=1024,min_count=2,symbols=0,arg_slots=0,arg_control=False):
        cap=max_tokens-LEX_START-symbols-arg_slots
        if cap<0 or min(symbols,arg_slots)<0:
            raise ValueError("Invalid vocabulary limits")
        reserve=min(128,cap//4)
        counts=Counter(part for text in texts for part in LEXEME.findall(text))
        frequent=[s for s,n in counts.most_common() if n>=min_count]
        keep=frequent[:cap-reserve]
        merges,subwords=learn_merges(counts,set(keep),reserve)
        known=list(dict.fromkeys(keep+subwords+frequent))[:cap]
        return cls([None]*LEX_START+known+[None]*(symbols+arg_slots),
                   symbols,arg_slots,arg_control,merges)

    def _decompose(self,word):
        seq=tuple(word)
        while len(seq)>1:
            eligible=[p for p in zip(seq,seq[1:]) if p in self.ranks]
            if not eligible:
                break
            seq=join_pair(seq,min(eligible,key=self.ranks.__getitem__))
        return tuple(v for piece in seq for v in
                     ([self.ids[piece]] if piece in self.ids
                      else [BYTE_START+b for b in piece.encode("utf-8")]))

    def literal_units(self,part):
        if self.ranks and len(part)>1 and IDENT.fullmatch(part):
            return self._split(part)
        return super().literal_units(part)
