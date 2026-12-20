import numpy as np
import scipy
from numpy import zeros,ones,sqrt,exp
class FilterBase():
    H=[]
    h=[]


class FilterRaiseCosine(FilterBase):
    def __init__(self,N,sps,rolloff,L=0):
        if sps==1:
            self.H=ones((N,))
            self.h = [1]
        else:
            f=np.arange(N/2+1)/(N/2)*sps
            H=zeros(f.shape)
            for k in range(N//2):
                if f[k]<1-rolloff:
                    H[k]=1
                elif f[k]<=1+rolloff:
                    H[k]=(1-np.sin(np.pi/2/rolloff*(f[k]-1)))/2
            self.H=np.hstack((H,H[:1:-1]))

            if L==0:
                self.h = [1]
            else:
                h = np.zeros((L-1,))
                for k in range(1,L):
                    t=k/sps
                    if(1-2*rolloff*t)==0:
                        h[k]=rolloff/2*np.sin(np.pi/2/rolloff)
                    else:
                        h[k]=np.sin(np.pi*t)/(np.pi*t)*np.cos(np.pi*rolloff*t)/(1-(2*rolloff*t)**2)
                self.h=np.hstack((h[::-1],1,h))

class FilterSRRC(FilterBase):
    def __init__(self,N,sps,rolloff,L=0):
        self.H=sqrt(FilterRaiseCosine(N,sps,rolloff).H)
        if L==0:
            self.h=[1]
        else:
            h=np.zeros((L,))
            for k in range(1,L):
                t=k/sps
                if t==1/(4*rolloff):
                    h[k]=rolloff/np.sqrt(2)*(1+2/np.pi)*np.sin(np.pi/4/rolloff)+(1-2/np.pi)*np.cos(np.pi/4/rolloff)
                else:
                    h[k]=np.sin(np.pi*t*(1-rolloff))+4*rolloff*t*np.cos(np.pi*(1+rolloff)*t)/(1-(4*rolloff*t)**2)/t/np.pi
            self.h=np.hstack((h[::-1],1,h))