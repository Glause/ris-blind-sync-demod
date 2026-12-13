"""Candidate scores. All methods here are blind to the onset and the true states."""
import numpy as np
from pilot import Q


def shape_scores(y,x,starts,states):
    # Repeat the existing phase-only compensation for each fitted candidate.
    idx = starts[:,None]+np.arange(len(x))
    corrected = np.broadcast_to(y, (len(starts),len(y))).copy()
    corrected[np.arange(len(starts))[:,None],idx] *= Q[states].conj()
    size = len(y)+len(x)-1
    kernel = np.fft.fft(x[::-1].conj(),n=size)
    response = np.fft.ifft(np.fft.fft(corrected,n=size)*kernel)[:,len(x)-1:len(y)]
    offset = np.arange(response.shape[1])[None,:]-starts[:,None]
    # Fixed mainlobe excludes the first null at +/-4 (fs/B=4).
    main = abs(offset)<4
    power = abs(response)**2
    side = np.where(main,0,power)
    peak = power[np.arange(len(starts)),starts]
    ideal = np.correlate(x,x,'full')
    padded = np.pad(ideal,(len(y),len(y)))
    target = padded[offset+len(x)-1+len(y)]
    def similarity(mask):
        signal = response*mask
        template = target*mask
        return (abs(np.sum(signal*template.conj(),axis=1))**2/
                (np.sum(abs(signal)**2,axis=1)*np.sum(abs(template)**2,axis=1)))
    return dict(pslr=peak/side.max(axis=1),
                islr=(power*main).sum(axis=1)/side.sum(axis=1),
                shape32=similarity(abs(offset)<=32), shape_all=similarity(True))


def logmean(a,axis):
    return np.logaddexp.reduce(a,axis=axis)-np.log(a.shape[axis])


def duration_scores(z,states,values,low=8,high=48,phases=8):
    # A common plug-in amplitude, with phase integrated over one quadrant.
    best = int(values.argmax())
    magnitude = abs(np.mean(z[best]*Q[states[best]].conj()))
    g = magnitude*np.exp(1j*np.arange(phases)*np.pi/(2*phases))
    m = z.shape[1]
    prefix = np.pad(np.cumsum(z.T,axis=0),((1,0),(0,0)))

    def emission(sums):
        a = 2*sums[...,None]*g.conj()
        return np.log((np.cosh(a.real)+np.cosh(a.imag))/2)

    # edge[t] covers the first or last t observations, including a partial block.
    first = emission(prefix[:high+1])
    last = emission(prefix[-1]-prefix[-1:-high-2:-1])
    periodic, aligned = [], []
    blocks = np.zeros((m+1,high-low+1,len(z),phases))
    for d in range(low,high+1):
        block = emission(prefix[d:]-prefix[:-d])
        blocks[d:,d-low] = block
        # For offset r, full blocks begin at r, r+d, ... . Pad absent terms with log(1).
        padded = np.pad(block,((0,(-len(block))%d),(0,0),(0,0)))
        total = padded.reshape(-1,d,len(z),phases).sum(axis=0)
        total += first[:d]+last[(m-np.arange(d))%d]
        aligned.append(total[0])
        periodic.append(logmean(total,0))
    by_period = logmean(np.stack(periodic),2)
    clock = logmean(by_period,0)
    locked = logmean(logmean(np.stack(aligned),2),0)

    # Renewal durations are independent uniform draws. Last block is right-censored.
    forward = np.zeros((m+1,len(z),phases))
    forward[1:] = -np.inf
    durations = np.arange(low,high+1)
    for end in range(low,m):
        n = min(end,high)-low+1
        terms = forward[end-durations[:n]]+blocks[end,:n]
        forward[end] = np.logaddexp.reduce(terms,axis=0)-np.log(len(durations))
    tail = np.arange(1,high+1)
    survival = np.minimum(1.,(high-tail+1)/len(durations))
    complete = forward[m-tail]+last[tail]+np.log(survival)[:,None,None]
    flexible = logmean(np.logaddexp.reduce(complete,axis=0),1)
    return dict(clock=clock,aligned=locked,renewal=flexible), low+by_period.argmax(axis=0)
