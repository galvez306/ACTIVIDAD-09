"""PSO industrial: 90 corridas reproducibles; Python 3, numpy, matplotlib."""
from pathlib import Path
import numpy as np
import csv
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
LO=np.array([50,150,2,10]); HI=np.array([150,250,10,60]); N=60; K=200

def model(x):
    v,t,p,d=np.asarray(x).T
    q=.35*(t-150)/100+.25*(p-2)/8+.4*(d-10)/50
    h=600/v+d/60+.2
    e=(8+.0018*v*v+.09*(t-150)+.7*(p-2))*h+.035*(t-150)
    return e,60*h,q
BASE=np.array([90,240,9,45]); E0,M0,_=model(BASE)
def evaluate(z):
    x=LO+z*(HI-LO); e,m,q=model(x)
    j=.5*(e/E0+m/M0)
    violation=np.maximum(0,.55-q)+np.maximum(0,x[:,0]-80-70*q)/70
    return j,violation

def run(seed,mode):
    rng=np.random.default_rng(seed); z=rng.random((N,4)); vel=np.zeros_like(z)
    j,c=evaluate(z); p=z.copy(); pj=j.copy(); pc=c.copy(); hist=[]; snapshots=[]
    for k in range(K+1):
        i=np.lexsort((pj,pc))[0]; g=p[i].copy()
        hist.append([pj[i] if pc[i]==0 else np.nan,np.mean(c==0),np.mean(np.std(z,axis=0)),pc[i]])
        if k in (0,20,200): snapshots.append(z.copy())
        if k==K: break
        w=[1,.7298,.9-.5*k/(K-1)][mode]
        vel=w*vel+1.49*rng.random(z.shape)*(p-z)+1.49*rng.random(z.shape)*(g-z)
        z=np.clip(z+vel,0,1); j,c=evaluate(z)
        better=(c<pc)|((c==pc)&(j<pj)); p[better]=z[better]; pj[better]=j[better]; pc[better]=c[better]
    x=LO+g*(HI-LO); e,m,q=model(x)
    return [mode,seed,*x,e,m,q,pj[i],pc[i]],np.array(hist),np.array(snapshots)

def main():
    names=['w = 1','w = 0.7298','w decreciente']; rows=[]; histories=[]; snaps=[]
    for mode in range(3):
        for seed in range(2026,2056):
            r,h,s=run(seed,mode); rows.append(r); histories.append(h); snaps.append(s)
    a=np.array(rows); h=np.array(histories).reshape(3,30,K+1,4); s=np.array(snaps).reshape(3,30,3,N,4)
    np.savez_compressed(OUT/'trayectorias.npz',hist=h,snapshots=s)
    with open(OUT/'resultados.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['variante','semilla','v','T','P','d','E','M','Q','J','violacion']);w.writerows(rows)
    assert np.all(a[:,10]==0), 'Hay soluciones finales no factibles'
    def save(n,title,xlabel='',ylabel=''):
        plt.title(title);plt.xlabel(xlabel);plt.ylabel(ylabel);plt.grid(alpha=.2);plt.tight_layout();plt.savefig(OUT/f'fig{n:02}.png',dpi=170);plt.close()
    for n,col,title,y in [(1,0,'Convergencia mediana','J'),(2,1,'Factibilidad de las posiciones actuales','Fracción factible'),(3,2,'Diversidad del enjambre','Desviación media normalizada')]:
        plt.figure(figsize=(7,3.2))
        for i in range(3):plt.plot(np.nanmedian(h[i,:,:,col],axis=0),label=names[i])
        plt.legend();save(n,title,'Iteración',y)
    for n,col,title,y in [(4,9,'Distribución del costo final','J'),(5,6,'Consumo energético final','kWh'),(6,7,'Tiempo final por lote','min'),(7,8,'Índice de calidad final','Q')]:
        plt.figure(figsize=(7,3.2));plt.boxplot([a[a[:,0]==i,col] for i in range(3)],labels=names)
        if n==7:plt.axhline(.55,ls='--',label='Mínimo');plt.legend()
        save(n,title,'Variante',y)
    plt.figure(figsize=(7,3.2));
    for i in range(3):plt.plot(range(K),[1,.7298,np.linspace(.9,.4,K)][i]*np.ones(K),label=names[i])
    plt.legend();save(8,'Programación de la inercia','Actualización','w')
    plt.figure(figsize=(7,3.2));
    for i in range(3):
        b=a[a[:,0]==i];plt.scatter(b[:,6],b[:,7],label=names[i],alpha=.65)
    plt.scatter(E0,M0,marker='*',s=110,label='Referencia');plt.legend();save(9,'Energía y tiempo de las soluciones finales','kWh','min')
    plt.figure(figsize=(7,3.2));
    for i,k in enumerate([0,20,200]):plt.scatter(s[1,0,i,:,0],s[1,0,i,:,1],label=f'Iteración {k}',alpha=.55)
    plt.legend();save(10,'Proyección del enjambre ponderado (semilla 2026)','Velocidad normalizada','Temperatura normalizada')
    plt.figure(figsize=(7,3.2)); best=np.array([a[a[:,0]==i][np.argmin(a[a[:,0]==i,9])] for i in range(3)]);plt.bar(names,100*(1-best[:,9]));save(11,'Mejora del mejor costo por variante','Variante','Reducción de J (%)')
    plt.figure(figsize=(7,3.2));
    for i in range(3):plt.plot(a[a[:,0]==i,1],a[a[:,0]==i,9],'.-',label=names[i])
    plt.legend();save(12,'Resultados por semilla','Semilla','J final')
    print('Base',model(BASE));
    for i in range(3):
        b=a[a[:,0]==i];print(names[i],b[np.argmin(b[:,9])], 'mean/std',b[:,9].mean(),b[:,9].std(ddof=1),'median',np.median(b[:,9]))
if __name__=='__main__':main()
