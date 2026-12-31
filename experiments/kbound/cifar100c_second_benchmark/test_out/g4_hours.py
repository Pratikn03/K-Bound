"""Expected hours of every session on the G4 machine, without that machine:  python3.11 g4_hours.py FOLDER_WITH_THE_RUN_CODE

The formula is that of the run code (time_test.expected_seconds). The times in it are the mean seconds per cell of the earlier CIFAR-10-C run on
that GPU type (one worker, ResNet-18). Guesses: POEM as slow as SAR, VGG-16 as slow as ResNet-18, 26,000 images per second in extra passes.
Not included: data, training, source pass, waiting for session A, copying. The timing test of the notebook replaces these numbers.
"""
import sys, os, tempfile
sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode=True
import kb100_common as K
src=open(os.path.join(sys.argv[1],"time_test.py")).read()
a=src.index("def expected_seconds"); b=src.index("def plan(")
ns={"K":K}; exec(src[a:b],ns); f=ns["expected_seconds"]
sec={("large_iid","mild"):(.82,.93,1.45),("large_iid","aggressive"):(3.15,3.68,6.30),("small","mild"):(.38,.48,.57),("small","aggressive"):(.95,1.46,1.92),("tiny","mild"):(.36,.47,.54),("tiny","aggressive"):(.88,1.40,1.77)}
rate=26000.; extra=15000/rate+.04
grid={"|".join(k):{"seconds":sum(v)+3*extra+2000/rate,"by_method":{m:[x,extra] for m,x in zip(K.ADAPTERS,v)}} for k,v in sec.items()}
step={"tent":.0036,"eata":.0061,"sar":.0084,"poem":.0084,"poem_basic":.0084,"bn":.0015}
t=dict(grid=grid,processor_seconds_per_block=5.,saving_seconds_per_block=20.,images_per_second=rate,poem_cell={"large_iid":.35,"small":.3,"tiny":.3},replay_step={"large_iid":.03,"small":.0084,"tiny":.0084},aetta_seconds=11*2000/rate,
 long_step={f"{m}|{s}":v+.0015 for m,v in step.items() for s in (16,4)},long_start={f"{m}|{s}":.3 for m in step for s in (16,4)})
d=tempfile.mkdtemp(); K.write_json(K.settings_path(d),K.make_settings("cifar100c")); st=K.Settings(d)
for L,jobs in K.SESSION_JOBS.items():
    h=0; parts={}
    for j in jobs:
        x=f(j,t,st)/3600; h+=x; parts.setdefault(j[0],[0,0]); parts[j[0]][0]+=x; parts[j[0]][1]=h
    print(L," ".join(f"{p}: {x:.1f} h (done after {y:.1f});" for p,(x,y) in parts.items()))
