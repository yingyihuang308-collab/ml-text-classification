"""An explicit binary Perceptron and fixed, interpretable text features."""
import re
import numpy as np

DIGRAPHS = ('th','he','sh','wh','ou','ea','ij','aa','ee','oo','uu','oe','ui','eu','ch','sch','ng','ei')
WORDS = ('the','and','of','to','a','is','in','with','de','het','een','en','van','op','zijn','niet')

def text_features(texts, kind='engineered'):
    """No vocabulary is learned from dev/test. Counts ignore codepoints >=255."""
    result=[]
    for text in texts:
        #Lowercase first so capitalization does not become a language clue.
        lower=text.lower()
        if kind == 'letter_counts':
            row=np.zeros(255)
            for char in lower:
                if ord(char)<255:
                    row[ord(char)]+=1
        else:
            #Use full word tokens so the does not also match inside theatre.
            tokens=re.findall(r'[^\W\d_]+', lower, flags=re.UNICODE)
            letters=''.join(tokens)
            size=max(1,len(letters))
            row=[letters.count(chr(i))/size for i in range(97,123)]
            if kind == 'engineered':
                #Count overlapping patterns within tokens, never across word boundaries.
                denom=max(1,sum(max(0,len(t)-1) for t in tokens))
                row += [sum(sum(t.startswith(g,i) for i in range(len(t)-len(g)+1))
                            for t in tokens)/denom for g in DIGRAPHS]
                row += [tokens.count(w)/max(1,len(tokens)) for w in WORDS]
            elif kind != 'letter_frequency':
                raise ValueError(f'Unknown feature set: {kind}')
        result.append(row)
    return np.asarray(result,dtype=float)

class Perceptron:
    """Labels are 0/1 externally and -1/+1 during updates; ties predict 1."""
    def __init__(self, max_iter=50, shuffle=True, random_state=142):
        self.max_iter=max_iter
        self.shuffle=shuffle
        self.random_state=random_state

    def fit(self,X,y):
        X=np.asarray(X,dtype=float); y=np.asarray(y)
        if X.ndim!=2 or y.shape!=(len(X),) or not len(X):
            raise ValueError('X must be nonempty (n,d), y must have shape (n,).')
        if not np.isin(y,[0,1]).all() or self.max_iter<1:
            raise ValueError('Require labels 0/1 and positive max_iter.')
        #Signed labels let the same update rule handle both classes.
        signed=2*y-1
        self.coef_=np.zeros(X.shape[1]); self.intercept_=0.0
        self.mistakes_=[]; rng=np.random.default_rng(self.random_state)
        #Keep one seeded generator so each epoch gets a fresh, repeatable order.
        for _ in range(self.max_iter):
            order=rng.permutation(len(X)) if self.shuffle else np.arange(len(X))
            mistakes=0
            for i in order:
                if signed[i]*(X[i]@self.coef_+self.intercept_)<=0:
                    self.coef_+=signed[i]*X[i]
                    self.intercept_+=signed[i]
                    mistakes+=1
            self.mistakes_.append(mistakes)
            #A clean pass means there is nothing left to update.
            if mistakes==0:
                break
        self.n_iter_=len(self.mistakes_)
        return self

    def decision_function(self,X):
        return np.asarray(X)@self.coef_+self.intercept_

    def predict(self,X):
        return (self.decision_function(X)>=0).astype(int)
