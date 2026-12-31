"""Run one of the repository's generators, unmodified, with a correct gradient for the first normalization layer on MPS (any torch version).
    python -B run_correct.py REPO SCRIPT <arguments of SCRIPT>
SCRIPT is relative to REPO. Works for the CIFAR/ImageNet-C generator and for every runner that imports wilds/tta_methods.py.
Gradient: each adapted copy gets a hook that makes its input batch require a gradient whenever gradients are recorded. Nothing else changes.
KB_FEATURES_CPU=1: the CIFAR/ImageNet-C generator computes the 11 features on the CPU (repair of the wrong frozen-model features on ImageNet-C)."""
import copy,os,runpy,sys
import torch
def _pre(mod,inp):
    x=inp[0]
    if torch.is_grad_enabled() and not x.requires_grad: return (x.detach().requires_grad_(True),)+tuple(inp[1:])
def patch(M):
    o=M._clone_for_tta
    def clone(*a,**k):
        r=o(*a,**k); r[0].register_forward_pre_hook(_pre); return r
    M._clone_for_tta=clone
    if os.environ.get("KB_FEATURES_CPU")=="1":
        e=M.evidence_vector
        def ev(f,a,x,*r):
            y=e(copy.deepcopy(f).cpu(),copy.deepcopy(a).cpu(),x.cpu(),*r); f.eval(); a.eval(); return y
        M.evidence_vector=ev
def main():
    R=os.path.abspath(sys.argv[1]); S=os.path.join(R,sys.argv[2]); D=os.path.dirname(S)
    sys.path[:0]=[D,os.path.join(R,"experiments/kbound/wilds"),R,os.path.join(R,"src")]; sys.argv=[S]+sys.argv[3:]
    if os.path.basename(S)=="cifar_tent_mps_v2.py":
        import cifar_tent_mps_v2 as G; patch(G); G.main()
    elif "pacs" in os.path.basename(S):
        import cifar_tent_mps_v2 as G; patch(G); runpy.run_path(S,run_name="__main__")
    else:
        import tta_methods as T; patch(T); runpy.run_path(S,run_name="__main__")
if __name__=="__main__": main()
