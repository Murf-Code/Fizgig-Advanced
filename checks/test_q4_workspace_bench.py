"""Research CPU checks for archive-preserving decode/GEMM separation."""
from pathlib import Path
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import native_codec as codec
import geometry_codec as geo
import grouped_q6 as grouped
import q4_workspace_bench as ws


@pytest.mark.parametrize("dr,gr",[(128,512),(256,512),(384,512),(384,1024),(512,1536)])
def test_workspace_partial_tail(dr,gr):
    torch.manual_seed(42)
    p,s=codec.encode(torch.randn(1665,128).bfloat16(),"q4-had")
    ws.sweep(p,s,dr,gr,check=True)
    x=torch.randn(5,128).bfloat16()
    dy=torch.randn(5,1665).bfloat16()
    h=ws.h64("cpu")
    # Matching GEMM grouping: only the decoder/workspace allocation changes.
    torch.testing.assert_close(ws.fwd(x,p,s,dr,gr,h,"eager"),
                               grouped.forward(x,p,s,gr,False),rtol=.01,atol=.05)
    torch.testing.assert_close(ws.bwd(dy,p,s,dr,gr,h,"eager"),
                               grouped.backward(dy,p,s,gr,False),rtol=.01,atol=.05)


def test_h64():
    h=ws.h64("cpu")
    assert torch.equal(h@h,torch.eye(64))
    torch.manual_seed(42)
    x=torch.randn(8,128).bfloat16()
    for mode,mat in (("fp32",h),("bf16",h.bfloat16())):
        torch.testing.assert_close(ws.rotate(x,mat,mode),geo.hadamard(x),rtol=.01,atol=.01)
    z=torch.randn(8,128)
    torch.testing.assert_close(ws.rotate(z,h,"fp32"),geo.hadamard(z),rtol=1e-5,atol=1e-6)
