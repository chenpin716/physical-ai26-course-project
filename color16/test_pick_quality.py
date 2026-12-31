from types import SimpleNamespace
import torch
from color16.pick_quality import reason


def test_streamed_grasp_rejection():
    trace = SimpleNamespace(frames=torch.zeros(12,23),targets=torch.zeros(12,3),order=['black_0','white_0'])
    trace.frames[:,2]=.88
    trace.frames[:,18]=.710
    assert reason(trace,1,0,8,12,False) is None
    assert reason(trace,1,0,8,12,True)=='grasp retry'
    trace.frames[10,2]=.878
    assert reason(trace,1,0,8,12,False)=='insufficient grip height'
    trace.frames[10,2]=.880
    trace.frames[6,0]=.030
    assert reason(trace,1,0,8,12,False)=='lost alignment'
